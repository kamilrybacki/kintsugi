//! From what became of real decisions to labels.

use std::fmt::Write as _;
use std::path::Path;

use nemalite::domain::Activation;
use nemalite::feedback::{FileLog, Report, Verdict};
use serde_json::{Value, json};

use super::arguments::Arguments;
use super::report::{number, plural};
use super::{Answer, Failure, Session};
use crate::adapters::{SimpleMlpTrainer, read_log};
use crate::domain::{
    LabelSet, Measured, RawSample, Rng, Source, Task, label_of, measured::size_of,
};
use crate::ports::TeacherProvider;
use crate::services::{ENOUGH_TRIED, examine, pool, settle};

/// Share of right answers in an exam that a judge needs, in percent.
const PASS: usize = 80;

impl Session<'_> {
    /// Turns everything that was said about decisions into labels.
    pub(super) fn learn(&self, task: &Task, arguments: &Arguments) -> Result<Answer, Failure> {
        let spec = &task.spec;
        let reports = self.decisions(task, arguments)?;
        let mut new = LabelSet::default();
        for report in &reports {
            // If there are several, the newest counts.
            if let Some(label) = label_of(report) {
                new.correct(label);
            }
        }
        let settled = settle(&SimpleMlpTrainer::default(), spec, &reports);
        let settled = settled.map_err(Failure::other)?;
        let (scores, tried, is_enough) = (settled.scores, settled.tried, settled.is_enough());
        for label in pool(settled.labels) {
            new.insert(label);
        }

        let count = |is: fn(&Verdict) -> bool| reports.iter().filter(|r| is(&r.verdict)).count();
        let told = count(|verdict| matches!(verdict, Verdict::Right(_)));
        let costs = count(|verdict| matches!(verdict, Verdict::Costs { .. }));
        let all_scores = count(|verdict| matches!(verdict, Verdict::Score(_)));
        let open = count(|verdict| *verdict == Verdict::Unknown);
        let mut text = format!(
            "{}: {told} judged, {costs} with costs, {all_scores} with a score, {open} open\n",
            plural(reports.len(), "decision")
        );
        let mut details = json!({
            "decisions": reports.len(),
            "judged": told,
            "with_costs": costs,
            "with_score": all_scores,
            "open": open,
        });

        // How the function does out there, and not on labels.
        let judged: Vec<_> = (reports.iter())
            .filter_map(|report| Some((label_of(report)?, &report.answer[..])))
            .collect();
        if !judged.is_empty() && spec.activation == Activation::Sigmoid {
            let is_right = |(label, answer): &&(RawSample, &[f32])| label.target == *answer;
            let right = judged.iter().filter(is_right).count();
            let share = 100.0 * right as f64 / judged.len() as f64;
            let _ = writeln!(
                text,
                "right in {share:.1}% of the {} that can be told",
                judged.len()
            );
            details["right"] = json!(right);
            details["can_be_told"] = json!(judged.len());
            let bytes = self.weights(task)?.map_or(0, |weights| size_of(&weights));
            let goals = task.goals().iter().filter(|goal| !goal.is_about_size());
            let goals = goals.map(|goal| {
                let pairs = judged.iter().map(|(label, answer)| (label, *answer));
                Measured::of(goal, spec, bytes, pairs)
            });
            let goals: Vec<_> = goals
                .map(|goal| {
                    let missed = match goal.is_met() {
                        true => "",
                        false if goal.is_met_so_far() => " (but that could be luck)",
                        false => " (missed)",
                    };
                    format!("{goal}{missed}")
                })
                .collect();
            for goal in &goals {
                let _ = writeln!(text, "out there, {goal}");
            }
            details["goals"] = json!(goals);
        }
        if all_scores > 0 && !is_enough {
            let _ = writeln!(
                text,
                "nothing learned from the scores: {tried} of these decisions tried the other answer, \
                 it takes {ENOUGH_TRIED}. Make them with `{}::explore(input, 0.1)`",
                spec.name
            );
        }
        details["comparable_scores"] = json!(scores);
        details["tried_the_other_answer"] = json!(tried);

        let mut answer = if new.is_empty() {
            let next = format!("cargo nemalite review {} {}", spec.name, path(arguments)?);
            Answer {
                ok: true,
                text: format!("nothing to learn yet\nnext: {next}\n"),
                json: json!({ "ok": true, "function": spec.path(), "added": 0, "next": next }),
            }
        } else {
            self.record(task, new, false)?
        };
        answer.text.insert_str(0, &text);
        answer.json["decisions"] = details;
        Ok(answer)
    }

    /// Prints decisions that somebody should have a look at, for `label` to take back.
    pub(super) fn review(&mut self, task: &Task, arguments: &Arguments) -> Result<Answer, Failure> {
        let spec = &task.spec;
        let count = arguments.count.unwrap_or(50);
        let questions = self.questions(task, arguments, count, Source::Person)?;
        let mut csv = LabelSet::default().to_csv(spec);
        for input in &questions {
            let input: Vec<_> = input.iter().map(f32::to_string).collect();
            let blanks = vec![""; spec.outputs.len()];
            let _ = writeln!(csv, "{},{}", input.join(","), blanks.join(","));
        }
        let _ = writeln!(
            self.hints,
            "Fill in the columns that start with `=`, going by what would have been right:\n{}\n\
             Half of them are the ones the function was least sure of, the others are drawn at random.\n\
             next: cargo nemalite label {} <file> --by person",
            spec.behavior, spec.name
        );
        self.json = false;
        Ok(Answer {
            ok: true,
            text: csv,
            json: Value::Null,
        })
    }

    #[cfg(feature = "openai")]
    pub(super) fn judge(&self, task: &Task, arguments: &Arguments) -> Result<Answer, Failure> {
        use crate::adapters::{OpenAiConfig, OpenAiTeacher};

        let config = OpenAiConfig::from_env().map_err(Failure::other)?;
        self.judge_with(&OpenAiTeacher::new(config), task, arguments)
    }

    #[cfg(not(feature = "openai"))]
    pub(super) fn judge(&self, _: &Task, _: &Arguments) -> Result<Answer, Failure> {
        let hint = "`judge` needs the feature `compiler/openai`";
        Err(Failure::Usage(hint.into()))
    }

    /// Has a language model say what would have been right. It isn't told what the function said,
    /// because it would tend to agree.
    #[cfg_attr(not(any(test, feature = "openai")), allow(dead_code))]
    pub(super) fn judge_with(
        &self,
        judge: &impl TeacherProvider,
        task: &Task,
        arguments: &Arguments,
    ) -> Result<Answer, Failure> {
        let spec = &task.spec;
        let count = arguments.count.unwrap_or(200);
        let questions = self.questions(task, arguments, count, Source::Judge)?;
        let exam = pollster::block_on(examine(judge, task, &self.labels(task)?));
        let exam = exam.map_err(Failure::other)?;
        let right = exam.questions - exam.wrong.len();
        let pass = arguments.pass.unwrap_or(PASS);
        let mut text = format!(
            "exam: {right} of {} right, {pass}% needed\n",
            plural(exam.questions, "question")
        );
        let result = json!({ "questions": exam.questions, "right": right, "needed": pass });
        if exam.grade() * 100.0 < pass as f32 {
            for question in exam.wrong.iter().take(super::commands::SHOWN) {
                let _ = writeln!(
                    text,
                    "wrong for {}, which is {}",
                    super::report::named_values(spec.inputs, &question.input),
                    super::report::named_values(spec.outputs, &question.target)
                );
            }
            let next = "say more clearly in `behavior` what is meant, or ask a better model";
            let _ = writeln!(text, "nothing recorded\nnext: {next}");
            return Ok(Answer {
                ok: false,
                text,
                json: json!({
                    "ok": false, "function": spec.path(), "exam": result, "added": 0, "next": next,
                }),
            });
        }
        let dataset = pollster::block_on(judge.label(spec, &questions)).map_err(Failure::other)?;
        dataset.encode(spec).map_err(Failure::other)?;
        let mut new = LabelSet::default();
        for label in dataset.samples {
            new.insert(label.by(Source::Judge));
        }
        let mut answer = self.record(task, new, false)?;
        answer.text.insert_str(0, &text);
        answer.json["exam"] = result;
        Ok(answer)
    }

    /// The decisions in the log that a command names, or in its folder.
    fn decisions(&self, task: &Task, arguments: &Arguments) -> Result<Vec<Report>, Failure> {
        let given = path(arguments)?;
        let file = if Path::new(given).is_dir() {
            FileLog::in_folder(given).path(&task.spec)
        } else {
            given.into()
        };
        let wrong = |error: String| Failure::Other(format!("{}: {error}", file.display()).into());
        let text = std::fs::read_to_string(&file).map_err(|error| wrong(error.to_string()))?;
        read_log(&task.spec, &text).map_err(|error| wrong(error.to_string()))
    }

    /// Inputs of decisions that are still open for this source. Half of them are those the function
    /// was least sure of, where a label teaches most. The others are drawn at random, because a
    /// function can also be sure and wrong.
    fn questions(
        &self,
        task: &Task,
        arguments: &Arguments,
        count: usize,
        source: Source,
    ) -> Result<Vec<Vec<f32>>, Failure> {
        let spec = &task.spec;
        let labels = self.labels(task)?;
        let mut known = LabelSet::default();
        for label in labels.samples().filter(|label| label.source >= source) {
            known.insert(label.clone());
        }
        let mut open = Vec::new();
        for report in self.decisions(task, arguments)? {
            let is_covered = |input| {
                task.laws()
                    .iter()
                    .any(|(law, _)| law.covers(spec.inputs, input))
            };
            let is_open = report.verdict == Verdict::Unknown;
            if !is_open || known.contains(&report.input) || is_covered(&report.input) {
                continue;
            }
            // Not twice.
            known.insert(RawSample::new(report.input.clone(), report.answer).by(source));
            open.push(report.input);
        }
        if open.is_empty() {
            let hint = "there is no open decision, or a law decides about all of them";
            return Err(Failure::Other(hint.into()));
        }
        Rng::seeded(labels.len() as u64).shuffle(&mut open);
        let weights = self.weights(task)?;
        if let Some(weights) = weights.filter(|_| spec.activation == Activation::Sigmoid) {
            let doubt = |input: &Vec<f32>| {
                let values = spec.inputs.iter().zip(input);
                let seen: Vec<_> = values.map(|(one, &value)| one.normalize(value)).collect();
                let mut hidden = vec![0.0; weights.shape.hidden];
                let mut logits = vec![0.0; weights.shape.outputs];
                (weights.network()).logits(&seen, &mut hidden, &mut logits);
                logits.iter().map(|one| one.abs()).fold(f32::MAX, f32::min)
            };
            let mut doubts: Vec<_> = (0..open.len()).map(|i| (doubt(&open[i]), i)).collect();
            doubts.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut is_first = vec![false; open.len()];
            let least_sure = doubts.iter().take(count.div_ceil(2));
            least_sure.for_each(|&(_, i)| is_first[i] = true);
            let mut order: Vec<_> = (0..open.len()).collect();
            order.sort_by_key(|&i| !is_first[i]);
            open = order
                .into_iter()
                .map(|i| std::mem::take(&mut open[i]))
                .collect();
        }
        open.truncate(count);
        Ok(open)
    }
}

fn path(arguments: &Arguments) -> Result<&str, Failure> {
    match arguments.rest.as_slice() {
        [path] => Ok(path),
        _ => Err(Failure::Usage(format!(
            "`{}` needs the log of a `FileLog`, or its folder",
            arguments.command
        ))),
    }
}

/// Sources and how many labels each has given, as `200 by a person, 40 by a judge`.
pub(super) fn sources(labels: &LabelSet) -> Option<(String, Value)> {
    let sources = labels.sources();
    let named = || sources.iter().filter(|(one, _)| *one != Source::Unsaid);
    let text: Vec<_> = named()
        .map(|(source, count)| match source {
            Source::Person | Source::Judge | Source::Metric => {
                format!("{count} by a {}", source.name())
            }
            Source::Feedback | Source::Unsaid => format!("{count} by {}", source.name()),
        })
        .collect();
    let json = named().map(|(source, count)| (source.name().to_owned(), number(*count as f32)));
    (!text.is_empty()).then(|| (text.join(", "), Value::Object(json.collect())))
}
