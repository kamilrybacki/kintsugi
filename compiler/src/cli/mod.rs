//! `nemalite`, one command for everything between declaring a function and shipping it.
//!
//! Nematic functions live in your crate, so the command has to be part of it. Add this as
//! `src/bin/nemalite.rs` and list your functions:
//!
//! ```ignore
//! fn main() -> std::process::ExitCode {
//!     compiler::cli::run([my_crate::is_urgent::unfreeze().task()])
//! }
//! ```
//!
//! Results go to stdout and hints to stderr. With `--json` stdout is a single JSON object. The exit
//! code is 0 if everything is fine, 1 if a function isn't, and 2 if the command was wrong.

mod arguments;
mod commands;
mod feedback;
mod report;
mod watch;

use std::io::{self, IsTerminal, Write};
use std::process::ExitCode;

use nemalite::tuning::TuningTask;
use serde_json::{Value, json};

use crate::adapters::FsArtifactStore;
use crate::domain::Task;
use arguments::Arguments;

const HELP: &str = "\
Usage: nemalite <command> [function] [options]

  status                  What state every function is in, and what to do next
  sample <function>       Inputs that need a label, as CSV. Rows a law decides are filled in
      -n <count>            How many (default 100)
      --near-failures       Close to the eval cases that fail
  label <function> <csv>  Records labels. `-` reads from stdin. Newer labels replace older ones
      --by <source>         Who says so: `person`, `feedback`, `metric` or `judge`
      --from <origin>       Which customer, server or machine they are from, if the list doesn't say
      --replace             Forgets all others, for a list that you have edited
  labels <function>       The recorded labels, as CSV. The only way to read those of a sealed function
  ask <function>          Has a language model label inputs, see OpenAiConfig::from_env
      -n <count>            How many (default 500)
  learn <function> <log>  Turns what became of decisions into labels. The log, or its folder, is the
                          one of `nemalite::feedback::FileLog`
  review <function> <log> Decisions that nobody has said anything about, as CSV for `label --by person`
      -n <count>            How many (default 50)
  judge <function> <log>  Has a language model say what would have been right, after an exam
      -n <count>            How many (default 200)
      --pass <percent>      Right answers that it needs in the exam (default 80)
  freeze [function]       Trains on the recorded labels, proves the laws and stores the weights
  check [function]        Fails unless the weights follow from the labels, pass every eval case and
                          keep every law. Changes nothing, so it fits into CI
      --without-labels      Only cases and laws, for labels that can't be in the repository
  prove [function]        Has Lean confirm the laws and stores its proof
  watch [function]        Draws how learning in shadow mode is going, live on a terminal. Needs
                          `record_progress` in the `OnlineTuningConfig` of the running program
  key                     Makes a key for sealed functions. They read it from `NEMALITE_KEY`
  call <function> <...>   Runs the frozen weights on one input: 60 500 false false, or name=value

  --json                  One JSON object on stdout, except for `sample`, `labels` and `key`
";

/// Runs the command given on the command line for the listed functions.
pub fn run(functions: impl IntoIterator<Item = TuningTask>) -> ExitCode {
    let functions = functions.into_iter().collect();
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let store = FsArtifactStore::new();
    let code = Session {
        functions,
        store: &store,
        stdin: &mut io::stdin().lock(),
        out: &mut io::stdout().lock(),
        hints: &mut io::stderr().lock(),
        json: false,
        terminal: io::stdout().is_terminal(),
    }
    .run(&arguments);
    ExitCode::from(code)
}

/// Why a command could not do its job at all.
#[derive(Debug, thiserror::Error)]
enum Failure {
    /// The command line makes no sense.
    #[error("{0}")]
    Usage(String),
    #[error(transparent)]
    Other(#[from] Box<dyn std::error::Error + Send + Sync>),
}

impl Failure {
    fn other(error: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::Other(Box::new(error))
    }
}

/// What a command has to say, for people and for programs.
struct Answer {
    ok: bool,
    text: String,
    json: Value,
}

struct Session<'a> {
    functions: Vec<TuningTask>,
    store: &'a FsArtifactStore,
    stdin: &'a mut dyn io::Read,
    out: &'a mut dyn Write,
    /// For whatever is not the result, so that results can be piped.
    hints: &'a mut dyn Write,
    json: bool,
    /// Whether somebody is looking at `out`, rather than a program.
    terminal: bool,
}

impl Session<'_> {
    fn run(&mut self, arguments: &[String]) -> u8 {
        let answer = Arguments::parse(arguments).and_then(|arguments| {
            self.json = arguments.json;
            self.dispatch(&arguments)
        });
        // Nothing useful can be done if the terminal is gone.
        match answer {
            Ok(answer) if self.json => {
                let _ = writeln!(self.out, "{:#}", answer.json);
                u8::from(!answer.ok)
            }
            Ok(answer) => {
                let _ = write!(self.out, "{}", answer.text);
                u8::from(!answer.ok)
            }
            Err(failure) => {
                if arguments.iter().any(|argument| argument == "--json") {
                    let error = json!({ "ok": false, "error": failure.to_string() });
                    let _ = writeln!(self.out, "{error:#}");
                } else {
                    let _ = writeln!(self.hints, "error: {failure}");
                }
                match failure {
                    Failure::Usage(_) => 2,
                    Failure::Other(_) => 1,
                }
            }
        }
    }

    fn dispatch(&mut self, arguments: &Arguments) -> Result<Answer, Failure> {
        match arguments.command.as_str() {
            "help" => Ok(Answer {
                ok: true,
                text: HELP.to_owned(),
                json: json!({ "ok": true, "help": HELP }),
            }),
            "status" => self.status(&self.selected(arguments)?),
            "sample" => self.sample(&self.named(arguments)?, arguments),
            "labels" => self.labels_as_csv(&self.named(arguments)?),
            "key" => self.key(),
            "label" => self.label(&self.named(arguments)?, arguments),
            "learn" => self.learn(&self.named(arguments)?, arguments),
            "review" => self.review(&self.named(arguments)?, arguments),
            "judge" => self.judge(&self.named(arguments)?, arguments),
            "ask" => self.ask(&self.named(arguments)?, arguments),
            "freeze" => self.freeze(&self.selected(arguments)?),
            "check" => self.check(&self.selected(arguments)?, arguments),
            "prove" => self.prove(&self.selected(arguments)?),
            "watch" => self.watch(&self.selected(arguments)?),
            "call" => self.call(&self.named(arguments)?, arguments),
            unknown => Err(Failure::Usage(format!(
                "there is no command `{unknown}`, try `nemalite help`"
            ))),
        }
    }

    /// The function a command names, or all of them.
    fn selected(&self, arguments: &Arguments) -> Result<Vec<Task>, Failure> {
        if arguments.function.is_some() {
            return Ok(vec![self.named(arguments)?]);
        }
        if self.functions.is_empty() {
            let hint = "no functions are listed in `cli::run([..])`";
            return Err(Failure::Usage(hint.into()));
        }
        self.functions.iter().map(task).collect()
    }

    fn named(&self, arguments: &Arguments) -> Result<Task, Failure> {
        let known = || {
            let names = self.functions.iter().map(|function| function.spec.path());
            names.collect::<Vec<_>>().join(", ")
        };
        let Some(name) = &arguments.function else {
            let command = &arguments.command;
            let hint = format!("`{command}` needs a function: {}", known());
            return Err(Failure::Usage(hint));
        };
        let matching: Vec<_> = (self.functions.iter())
            .filter(|function| function.spec.name == name || function.spec.path() == *name)
            .collect();
        match matching.as_slice() {
            [function] => task(function),
            [] => Err(Failure::Usage(format!(
                "there is no function `{name}`, only {}",
                known()
            ))),
            _ => Err(Failure::Usage(format!(
                "`{name}` could be several functions, use the full path: {}",
                known()
            ))),
        }
    }
}

fn task(declared: &TuningTask) -> Result<Task, Failure> {
    let TuningTask {
        spec,
        eval_suite,
        laws,
        goals,
    } = declared.clone();
    Task::new(spec, eval_suite, laws)
        .and_then(|task| task.with_goals(goals))
        .map_err(|error| Failure::Other(format!("`{}`: {error}", spec.path()).into()))
}

#[cfg(test)]
mod tests;
