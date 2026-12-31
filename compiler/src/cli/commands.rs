use std::fmt::Write as _;
use std::io::Read;

use nemalite::WeightArtifact;
use nemalite::domain::{Asked, Feature, FeatureKind, Hidden, Shape};
use nemalite::macro_support::likeliest;
use serde_json::{Value, json};

use super::arguments::Arguments;
use super::feedback::sources;
use super::report::{
    Report, failure_json, failure_text, json_values, named_values, number, plural, rounded, schema,
};
use super::{Answer, Failure, Session};
use crate::adapters::{BoundProver, LeanProver, LocalEvalRunner, SimpleMlpTrainer};
use crate::domain::{Correction, EvalFailure, EvalReport, InputSampler, LabelSet, RawSample, Task};
use crate::ports::{ArtifactStore, EvalRunner, LawProver, Provenance, StoreError, Verdict};
use crate::services::{
    Attention, BuildConfig, BuildError, Builder, Built, Generation, Mistakes, Shortcomings,
};

/// Failing cases to print; `--json` has all of them.
pub(super) const SHOWN: usize = 5;

impl Session<'_> {
    pub(super) fn status(&self, tasks: &[Task]) -> Result<Answer, Failure> {
        let mut answer = self.reports(tasks, |task| {
            let mut report = self.inspect(task)?;
            // Here a function without weights is news, not an error.
            if report.state == "not frozen" {
                report.problems.clear();
            }
            Ok(report)
        })?;
        for (task, json) in (tasks.iter()).zip(functions(&mut answer.json)) {
            let spec = &task.spec;
            json["behavior"] = json!(spec.behavior);
            json["inputs"] = schema(spec.inputs);
            json["outputs"] = schema(spec.outputs);
        }
        Ok(answer)
    }

    pub(super) fn check(&self, tasks: &[Task], arguments: &Arguments) -> Result<Answer, Failure> {
        self.reports(tasks, |task| {
            let mut report = self.inspect(task)?;
            let (Some(weights), labels) = (self.weights(task)?, self.labels(task)?) else {
                return Ok(report);
            };
            if arguments.without_labels {
                report.facts.push("not compared with the labels".into());
                return Ok(report);
            }
            if labels.is_empty() {
                // Otherwise anybody could commit weights that nobody can trace back to anything.
                let why = "no labels are recorded, so nobody can tell where the weights come from";
                report.problems.push(why.into());
                report.state = "broken";
                report.next = Some(format!(
                    "commit `.nemalite/labels/{}.{}`, or pass `--without-labels` if they have to stay \
                     out of the repository",
                    task.spec.hash,
                    if task.spec.sealed { "sealed" } else { "csv" }
                ));
                return Ok(report);
            }
            match build(task, &labels) {
                Ok(rebuilt) if rebuilt.weights == weights => {
                    let fact = "the labels give exactly these weights";
                    report.facts.push(fact.into());
                }
                Ok(_) => report.problems.push(
                    "the recorded labels give other weights than the ones in `.nemalite/artifacts/`"
                        .into(),
                ),
                Err(BuildError::NotReady(shortcomings)) => {
                    let is_news = report.problems.is_empty();
                    let why = "the recorded labels aren't enough for the current cases and laws";
                    report.problems.push(why.into());
                    if is_news {
                        report.fall_short(task, &shortcomings);
                    }
                }
                Err(error) => return Err(Failure::other(error)),
            }
            if !report.problems.is_empty() {
                report.state = "broken";
                report.next = Some(format!("cargo nemalite freeze {}", task.spec.name));
            }
            Ok(report)
        })
    }

    pub(super) fn freeze(&self, tasks: &[Task]) -> Result<Answer, Failure> {
        self.reports(tasks, |task| {
            let labels = self.labels(task)?;
            if labels.is_empty() {
                let mut report = Report::new(task, "not frozen");
                report.problems.push("there are no labels yet".into());
                report.next = Some(format!("cargo nemalite sample {}", task.spec.name));
                return Ok(report);
            }
            let mut lineage = Lineage::default();
            match build_watched(task, &labels, &mut |generation| lineage.add(generation)) {
                Ok(Built {
                    weights,
                    goals,
                    mistakes,
                    attention,
                    ..
                }) => {
                    let provenance = Provenance {
                        labels: labels.len(),
                        eval_cases: task.suite.cases().len(),
                        laws: task.laws().len(),
                    };
                    let readable = !self.store.readable(&task.spec).is_empty();
                    (self.store.save(&task.spec, &weights, provenance)).map_err(Failure::other)?;
                    (self.store.note_goals(&task.spec, &goals)).map_err(Failure::other)?;
                    let mut report = self.inspect(task)?;
                    if let Some(mistakes) = mistakes {
                        report.pay(mistakes);
                    }
                    if let Some(attention) = attention {
                        report.heed(attention);
                    }
                    if readable {
                        let fact = "it's sealed now, but what was readable before is still in the \
                                    history of your repository";
                        report.facts.push(fact.into());
                    }
                    report.next = Some("commit `.nemalite/` and `nemalite.lock`".into());
                    lineage.tell(&mut report, weights.shape);
                    Ok(report)
                }
                Err(BuildError::NotReady(shortcomings)) => {
                    let mut report = Report::new(task, "not frozen");
                    report.facts.push(plural(labels.len(), "label"));
                    report.fall_short(task, &shortcomings);
                    let only_goals = shortcomings.unproven_laws.is_empty();
                    report.next = Some(if shortcomings.report.failures.is_empty() && only_goals {
                        format!(
                            "cargo nemalite sample {} for more labels, or ask for less",
                            task.spec.name
                        )
                    } else if shortcomings.report.failures.is_empty() {
                        "look for labels or cases that contradict the law".into()
                    } else {
                        let step =
                            format!("cargo nemalite sample {} --near-failures", task.spec.name);
                        let has_facts = labels.samples().any(|label| label.source.is_fact());
                        let or =
                            ". If feedback is right and the case isn't anymore, change the case";
                        step + if has_facts { or } else { "" }
                    });
                    Ok(report)
                }
                Err(error) => Err(Failure::other(error)),
            }
        })
    }

    pub(super) fn prove(&self, tasks: &[Task]) -> Result<Answer, Failure> {
        self.reports(tasks, |task| {
            let mut report = self.inspect(task)?;
            let Some(weights) = self.weights(task)? else {
                return Ok(report);
            };
            if task.laws().is_empty() {
                report.facts.push("no laws, so nothing to prove".into());
                return Ok(report);
            }
            let proof = LeanProver::export(task, &weights)
                .and_then(|proof| LeanProver::default().check(&proof).map(|()| proof));
            match proof {
                Ok(_) if task.spec.sealed => {
                    let fact = "Lean agrees. The proof isn't kept, because it contains the weights";
                    report.facts.push(fact.into());
                }
                Ok(proof) => {
                    let path =
                        (self.store.save_proof(&task.spec, &proof)).map_err(Failure::other)?;
                    let fact = format!("Lean agrees, see {}", path.display());
                    report.facts.push(fact);
                    (report.details).insert("proof".into(), json!(path.display().to_string()));
                }
                Err(error) => report.problems.push(error.to_string()),
            }
            Ok(report)
        })
    }

    pub(super) fn sample(&mut self, task: &Task, arguments: &Arguments) -> Result<Answer, Failure> {
        let spec = &task.spec;
        let labels = self.labels(task)?;
        let count = arguments.count.unwrap_or(100);
        // Other inputs every time labels were added.
        let sampler = InputSampler::seeded(labels.len() as u64);

        let failures: Vec<EvalFailure> = if arguments.near_failures {
            match build(task, &labels) {
                Err(BuildError::NotReady(shortcomings)) => shortcomings.report.failures,
                Ok(_) => Vec::new(),
                Err(error) => return Err(Failure::other(error)),
            }
        } else {
            Vec::new()
        };
        if arguments.near_failures && failures.is_empty() {
            let hint = "no eval case fails, so there is nothing to sample near";
            return Err(Failure::Other(hint.into()));
        }

        let header = LabelSet::default().to_csv(spec);
        let mut csv = header.clone();
        let mut fresh = LabelSet::default();
        // Rounding can make inputs collide, so a few extra draws are needed.
        for _ in 0..20 {
            let inputs = if arguments.near_failures {
                sampler.near(spec, &failures, count)
            } else {
                sampler.random(spec, count)
            };
            for input in inputs {
                let input: Vec<f32> = (spec.inputs.iter().zip(input))
                    .map(|(feature, value)| tidy(feature, value))
                    .collect();
                let blank = RawSample::new(input, vec![0.0; spec.outputs.len()]);
                if fresh.len() == count || labels.contains(&blank.input) {
                    continue;
                }
                fresh.insert(blank);
            }
            if fresh.len() == count {
                break;
            }
        }
        let mut decided = 0;
        for sample in fresh.samples() {
            let input: Vec<_> = sample.input.iter().map(f32::to_string).collect();
            let encoded = sample.encode(spec).map_err(Failure::other)?;
            let law = (task.laws().iter()).find(|(_, region)| region.contains(&encoded.input));
            decided += usize::from(law.is_some());
            let answer: Vec<_> = match law {
                Some((law, _)) => law.expected.iter().map(f32::to_string).collect(),
                None => vec![String::new(); spec.outputs.len()],
            };
            let _ = writeln!(csv, "{},{}", input.join(","), answer.join(","));
        }

        let _ = writeln!(
            self.hints,
            "Fill in the columns that start with `=`, going by this description:\n{}",
            spec.behavior
        );
        if decided > 0 {
            let _ = writeln!(self.hints, "{decided} rows are decided by a law already.");
        }
        self.json = false;
        Ok(Answer {
            ok: true,
            text: csv,
            json: Value::Null,
        })
    }

    pub(super) fn label(&mut self, task: &Task, arguments: &Arguments) -> Result<Answer, Failure> {
        let [path] = arguments.rest.as_slice() else {
            let hint = "`label` needs a CSV file, or `-` for stdin";
            return Err(Failure::Usage(hint.into()));
        };
        let mut text = String::new();
        let read = if path == "-" {
            self.stdin.read_to_string(&mut text)
        } else {
            std::fs::File::open(path).and_then(|mut file| file.read_to_string(&mut text))
        };
        read.map_err(|error| Failure::Other(format!("{path}: {error}").into()))?;
        let new = LabelSet::from_csv_by(&task.spec, &text, arguments.by)
            .map_err(|error| Failure::Other(format!("{path}: {error}").into()))?;
        let new = match &arguments.from {
            Some(origin) => new.all_of(origin),
            None => new,
        };
        self.record(task, new, arguments.replace)
    }

    /// The table that `label --replace` takes back.
    pub(super) fn labels_as_csv(&mut self, task: &Task) -> Result<Answer, Failure> {
        let labels = self.labels(task)?;
        self.json = false;
        Ok(Answer {
            ok: true,
            text: labels.to_csv(&task.spec),
            json: Value::Null,
        })
    }

    #[cfg(feature = "sealed")]
    pub(super) fn key(&mut self) -> Result<Answer, Failure> {
        let mut bytes = [0; 32];
        getrandom::fill(&mut bytes)
            .map_err(|error| Failure::Other(format!("no random numbers: {error}").into()))?;
        let _ = writeln!(
            self.hints,
            "Put it into `{}` and keep it out of the repository. Without it nobody can read sealed \
             weights and labels again, not even you.",
            nemalite::sealed::VARIABLE
        );
        self.json = false;
        let key = nemalite::sealed::Key::from_bytes(bytes);
        Ok(Answer {
            ok: true,
            text: format!("{}\n", *key.to_hex()),
            json: Value::Null,
        })
    }

    #[cfg(not(feature = "sealed"))]
    pub(super) fn key(&self) -> Result<Answer, Failure> {
        let hint = "`key` needs the feature `compiler/sealed`";
        Err(Failure::Usage(hint.into()))
    }

    /// Adds labels to the recorded ones, or puts them in their place, and says what that means.
    pub(super) fn record(
        &self,
        task: &Task,
        new: LabelSet,
        replace: bool,
    ) -> Result<Answer, Failure> {
        let spec = &task.spec;
        let mut labels = self.labels(task)?;
        let removed = if replace {
            labels.keep_inputs_of(&new)
        } else {
            0
        };
        let (mut added, mut changed, mut refused, mut overruled) = (0, 0, 0, 0);
        for known in new.inputs() {
            let is_overruled = |one: &RawSample| task.overrule(one).target != one.target;
            overruled += usize::from(known.iter().any(is_overruled));
            match labels.correct_with(known) {
                Correction::Added => added += known.len(),
                Correction::Changed => changed += 1,
                Correction::Confirmed => {}
                Correction::Refused => refused += 1,
            }
        }
        (self.store.save_labels(spec, &labels)).map_err(Failure::other)?;

        let total = labels.len();
        let gone = if replace {
            format!(", {removed} removed")
        } else {
            String::new()
        };
        let mut text = format!(
            "{} added, {changed} changed{gone}, {total} in total\n",
            plural(added, "label")
        );
        if overruled > 0 {
            let _ = writeln!(text, "{overruled} contradict a law, which wins");
        }
        if refused > 0 {
            let _ = writeln!(
                text,
                "{refused} left out, because somebody who is trusted more has labelled them"
            );
        }
        let next = format!("cargo nemalite freeze {}", spec.name);
        let _ = writeln!(text, "next: {next}");
        Ok(Answer {
            ok: true,
            text,
            json: json!({
                "ok": true,
                "function": spec.path(),
                "added": added,
                "changed": changed,
                "removed": removed,
                "refused": refused,
                "total": total,
                "overruled_by_laws": overruled,
                "next": next,
            }),
        })
    }

    #[cfg(feature = "openai")]
    pub(super) fn ask(&self, task: &Task, arguments: &Arguments) -> Result<Answer, Failure> {
        use crate::adapters::{OpenAiConfig, OpenAiTeacher};
        use crate::ports::TeacherProvider;

        let teacher = OpenAiTeacher::new(OpenAiConfig::from_env().map_err(Failure::other)?);
        let count = arguments.count.unwrap_or(500);
        let dataset = pollster::block_on(teacher.synthesize_dataset(&task.spec, count))
            .map_err(Failure::other)?;
        dataset.encode(&task.spec).map_err(Failure::other)?;
        let mut new = LabelSet::default();
        new.extend(dataset);
        self.record(task, new, false)
    }

    #[cfg(not(feature = "openai"))]
    pub(super) fn ask(&self, _: &Task, _: &Arguments) -> Result<Answer, Failure> {
        let hint = "`ask` needs the feature `compiler/openai`";
        Err(Failure::Usage(hint.into()))
    }

    pub(super) fn call(&self, task: &Task, arguments: &Arguments) -> Result<Answer, Failure> {
        let spec = &task.spec;
        let input = parse_input(spec.inputs, &arguments.rest)?;
        let Some(weights) = self.weights(task)? else {
            let hint = format!("`{}` has no frozen weights yet", spec.path());
            return Err(Failure::Other(hint.into()));
        };
        let seen: Vec<f32> = (spec.inputs.iter().zip(&input))
            .map(|(feature, &value)| feature.normalize(value))
            .collect();
        let mut hidden = vec![0.0; weights.shape.hidden];
        let mut output = vec![0.0; weights.shape.outputs];
        (weights.network()).forward(&seen, &mut hidden, &mut output);
        let output: Vec<f32> = (spec.outputs.iter().zip(&output))
            .map(|(feature, &value)| feature.denormalize(value))
            .collect();
        // Two options can look the same once they are rounded.
        let largest = likeliest(&output);
        let is_yes: Vec<bool> = (output.iter().enumerate())
            .map(|(slot, &value)| match spec.asked {
                Asked::Largest => slot == largest,
                Asked::Values | Asked::YesOrNo => value > 0.5,
            })
            .collect();
        let output = rounded(spec.outputs, &output);
        let names = crate::domain::feature_names(spec.outputs);
        let mut text = String::new();
        for (slot, (name, feature)) in names.iter().zip(spec.outputs).enumerate() {
            let value = output[slot];
            let _ = match feature.kind {
                FeatureKind::Flag => writeln!(text, "{name}: {} ({value})", is_yes[slot]),
                _ => writeln!(text, "{name}: {value}"),
            };
        }
        let raw = names.into_iter().zip(output.iter().map(|&v| number(v)));
        Ok(Answer {
            ok: true,
            text,
            json: json!({
                "ok": true,
                "function": spec.path(),
                "input": json_values(spec.inputs, &input),
                "output": Value::Object(raw.collect()),
            }),
        })
    }

    /// Everything that can be said about a function without training.
    fn inspect(&self, task: &Task) -> Result<Report, Failure> {
        let spec = &task.spec;
        let labels = self.labels(task)?;
        let (sources, origins) = (sources(&labels), labels.origins());
        let labels = labels.len();
        let (cases, laws) = (task.suite.cases().len(), task.laws().len());
        let Some(weights) = self.weights(task)? else {
            let mut report = Report::new(task, "not frozen");
            let facts = [
                plural(labels, "label"),
                plural(cases, "eval case"),
                plural(laws, "law"),
            ];
            report.facts.push(facts.join(", "));
            report.problems.push("there are no frozen weights".into());
            let step = if labels == 0 { "sample" } else { "freeze" };
            report.next = Some(format!("cargo nemalite {step} {}", spec.name));
            report.count(labels, cases, laws);
            return Ok(report);
        };

        let evaluation = LocalEvalRunner::default().evaluate(spec, &weights, &task.suite);
        let mut unproven_laws = Vec::new();
        for (law, region) in task.laws() {
            let problem = match BoundProver::default().prove(spec, &weights, law, region) {
                Verdict::Proven => continue,
                Verdict::Broken { input } => {
                    format!("does not hold for {}", named_values(spec.inputs, &input))
                }
                Verdict::Undecided { .. } => "could not be proven".into(),
                Verdict::Rejected { reason } => reason,
            };
            unproven_laws.push(format!("`{law}` {problem}"));
        }

        let mut report = Report::new(task, "frozen");
        let noted = self.store.load_goals(spec).map_err(Failure::other)?;
        let bytes = weights.to_bytes().len();
        let sealed = if spec.sealed { " before sealing" } else { "" };
        report.facts.push(format!(
            "{bytes} bytes{sealed}, {}, {} of {} pass, {} of {} proven",
            plural(labels, "label"),
            cases - evaluation.failures.len(),
            plural(cases, "eval case"),
            laws - unproven_laws.len(),
            plural(laws, "law"),
        ));
        if let Some((text, json)) = sources {
            report.facts.push(format!("of the labels, {text}"));
            (report.details).insert("labels_by".into(), json);
        }
        if origins > 0 {
            report
                .facts
                .push(format!("they are from {}", plural(origins, "origin")));
            (report.details).insert("origins".into(), json!(origins));
        }
        report.goals(&noted);
        if spec.hidden == Hidden::Grown {
            report.facts.push(format!("its shape is {}", weights.shape));
        }
        report.count(labels, cases, laws);
        let shape: Vec<_> = weights.shape.widths().collect();
        (report.details).insert("shape".into(), json!(shape));
        (report.details).insert("bytes".into(), json!(bytes));
        (report.details).insert("artifact".into(), json!(artifact(task)));
        (report.details).insert("sealed".into(), json!(spec.sealed));
        report.fall_short(
            task,
            &Shortcomings {
                report: evaluation,
                unproven_laws,
                unmet_goals: Vec::new(),
            },
        );
        if !report.problems.is_empty() {
            report.state = "broken";
            report.next = Some(format!("cargo nemalite freeze {}", spec.name));
        }
        Ok(report)
    }

    pub(super) fn weights(&self, task: &Task) -> Result<Option<WeightArtifact>, Failure> {
        self.store.load(&task.spec).map_err(Failure::other)
    }

    pub(super) fn labels(&self, task: &Task) -> Result<LabelSet, Failure> {
        (self.store.load_labels(&task.spec)).map_err(|error: StoreError| Failure::other(error))
    }

    fn reports(
        &self,
        tasks: &[Task],
        report: impl Fn(&Task) -> Result<Report, Failure>,
    ) -> Result<Answer, Failure> {
        let reports = tasks.iter().map(report).collect::<Result<Vec<_>, _>>()?;
        let ok = reports.iter().all(|report| report.problems.is_empty());
        let functions: Vec<_> = reports.iter().map(Report::json).collect();
        Ok(Answer {
            ok,
            text: reports.iter().map(Report::text).collect(),
            json: json!({ "ok": ok, "functions": functions }),
        })
    }
}

impl Report {
    fn count(&mut self, labels: usize, cases: usize, laws: usize) {
        self.details.insert("labels".into(), json!(labels));
        self.details.insert("eval_cases".into(), json!(cases));
        self.details.insert("laws".into(), json!(laws));
    }

    /// What became of the goals when the weights were frozen.
    fn goals(&mut self, goals: &[String]) {
        self.facts.extend(goals.iter().cloned());
        if !goals.is_empty() {
            self.details.insert("goals".into(), json!(goals));
        }
    }

    /// What the goals cost.
    fn pay(&mut self, mistakes: Mistakes) {
        let Mistakes {
            count,
            without_goals,
            labels,
        } = mistakes;
        let percent = |count: usize| format!("{:.1}%", 100.0 * count as f64 / labels as f64);
        self.facts.push(format!(
            "wrong answers to labels it hasn't seen: {}, without the goals {}",
            percent(count),
            percent(without_goals)
        ));
        let details = json!({
            "count": count,
            "without_goals": without_goals,
            "labels": labels,
        });
        (self.details).insert("mistakes".into(), details);
    }

    /// What feedback has changed.
    fn heed(&mut self, attention: Attention) {
        self.facts.push(attention.to_string());
        let share = |share: f32| number((share * 1000.0).round() / 1000.0);
        let details = json!({
            "facts": attention.facts,
            "opinions": attention.opinions,
            "factor": attention.factor,
            "judge_trusted": attention.trusted > 0,
            "wrong_before": share(attention.before),
            "wrong_after": share(attention.after),
        });
        (self.details).insert("feedback".into(), details);
    }

    fn fall_short(&mut self, task: &Task, shortcomings: &Shortcomings) {
        let EvalReport {
            cases, failures, ..
        } = &shortcomings.report;
        if !failures.is_empty() {
            self.problems
                .push(format!("{} of {cases} eval cases fail", failures.len()));
            let shown = failures.iter().take(SHOWN);
            self.problems
                .extend(shown.map(|failure| failure_text(task, failure)));
            self.failing = (failures.iter())
                .map(|failure| failure_json(task, failure))
                .collect();
        }
        self.problems.extend(shortcomings.unproven_laws.clone());
        let goals = shortcomings.unmet_goals.iter();
        self.problems
            .extend(goals.map(|goal| format!("goal {goal}")));
    }
}

/// How a network of `hidden = auto` came to its shape.
#[derive(Default)]
struct Lineage {
    /// Shapes that would have been the choice at some point, without repetitions.
    choices: Vec<Shape>,
    last: Option<Generation>,
}

impl Lineage {
    fn add(&mut self, generation: Generation) {
        if generation.number == 0 {
            // Another attempt.
            self.choices.clear();
        }
        if self.choices.last() != Some(&generation.choice) {
            self.choices.push(generation.choice);
        }
        self.last = Some(generation);
    }

    fn tell(mut self, report: &mut Report, shape: Shape) {
        let Some(last) = self.last else { return };
        // Laws and eval cases can ask for a bigger one than the labels did.
        if self.choices.last() != Some(&shape) {
            self.choices.push(shape);
        }
        let count = self.choices.len();
        // Where it began and how it ended is enough.
        let shapes = self.choices.iter().enumerate();
        let mut shown: Vec<_> = shapes
            .filter(|(i, _)| *i == 0 || i + SHOWN > count)
            .map(|(_, shape)| shape.to_string())
            .collect();
        if shown.len() < count {
            shown.insert(1, "…".into());
        }
        let (generations, networks) = (last.number + 1, last.networks);
        report.facts.push(format!(
            "found it in {} with {}: {}",
            plural(generations, "generation"),
            plural(networks, "network"),
            shown.join(", ")
        ));
        let details = &mut report.details;
        details.insert("generations".into(), json!(generations));
        details.insert("networks_tried".into(), json!(networks));
    }
}

/// Exactly what `freeze()` does.
fn build(task: &Task, labels: &LabelSet) -> Result<Built, BuildError> {
    build_watched(task, labels, &mut |_| {})
}

fn build_watched(
    task: &Task,
    labels: &LabelSet,
    watch: &mut dyn FnMut(Generation),
) -> Result<Built, BuildError> {
    Builder {
        trainer: &SimpleMlpTrainer::default(),
        evaluator: &LocalEvalRunner::default(),
        prover: &BoundProver::default(),
        config: BuildConfig::default(),
    }
    .build_watched(task, labels, watch)
}

fn functions(answer: &mut Value) -> impl Iterator<Item = &mut Value> {
    (answer["functions"].as_array_mut())
        .expect("reports are a list")
        .iter_mut()
}

fn artifact(task: &Task) -> String {
    let extension = if task.spec.sealed { "sealed" } else { "bin" };
    format!(".nemalite/artifacts/{}.{extension}", task.spec.hash)
}

/// Rounds to about a thousandth of the range. Easier to read, and cheaper to send to a model.
fn tidy(feature: &Feature, value: f32) -> f32 {
    let (size, limits) = match feature.kind {
        FeatureKind::Flag => return value,
        FeatureKind::Range { min, max } => (max - min, (min, max)),
        FeatureKind::Real => (1.0, (f32::MIN, f32::MAX)),
    };
    let decimals = (3 - size.log10().floor() as i32).max(0) as usize;
    let tidy: f32 = format!("{value:.decimals$}").parse().unwrap_or(value);
    // Not `-0`, and not outside because of rounding.
    tidy.clamp(limits.0, limits.1) + 0.0
}

/// Values in order, or as `name=value` in any order.
fn parse_input(features: &[Feature], words: &[String]) -> Result<Vec<f32>, Failure> {
    let names = crate::domain::feature_names(features);
    let expected = || Failure::Usage(format!("the input needs {}", names.join(", ")));
    if words.len() != features.len() {
        return Err(expected());
    }
    let mut input = vec![None; features.len()];
    for (position, word) in words.iter().enumerate() {
        let (slot, text) = match word.split_once('=') {
            Some((name, text)) => {
                let slot = names.iter().position(|known| known == name);
                (slot.ok_or_else(expected)?, text)
            }
            None => (position, word.as_str()),
        };
        let value = match text {
            "true" => Ok(1.0),
            "false" => Ok(0.0),
            text => text.parse::<f32>(),
        };
        let wrong = |_| Failure::Usage(format!("`{text}` is not a number, true or false"));
        input[slot] = Some(value.map_err(wrong)?);
    }
    input
        .into_iter()
        .collect::<Option<_>>()
        .ok_or_else(expected)
}
