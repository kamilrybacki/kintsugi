use nemalite::domain::RawCase;
use nemalite::law::{Law, at_least, is};

use super::*;
use crate::domain::{LabelSet, RawSample, SAMPLE_SPEC as SPEC};

/// One function and a folder of its own. `overloaded` means a load above 6 unless idle.
struct Lab {
    folder: tempfile::TempDir,
    task: TuningTask,
}

struct Printed {
    code: u8,
    out: String,
    hints: String,
}

impl Lab {
    fn new() -> Self {
        let case = |load: f32, idle: f32, expected: f32| RawCase {
            input: vec![load, idle],
            expected: vec![expected],
        };
        Self {
            folder: tempfile::tempdir().unwrap(),
            task: TuningTask {
                spec: SPEC,
                eval_suite: vec![case(9.0, 0.0, 1.0), case(5.0, 0.0, 0.0)],
                laws: vec![Law::when(is("idle")).returns(false).into()],
                goals: vec![],
            },
        }
    }

    fn run(&self, line: &str, stdin: &str) -> Printed {
        let arguments: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        let (mut out, mut hints) = (Vec::new(), Vec::new());
        let code = Session {
            functions: vec![self.task.clone()],
            store: &FsArtifactStore::rooted_at(self.folder.path()),
            stdin: &mut stdin.as_bytes(),
            out: &mut out,
            hints: &mut hints,
            json: false,
            terminal: false,
        }
        .run(&arguments);
        Printed {
            code,
            out: String::from_utf8(out).unwrap(),
            hints: String::from_utf8(hints).unwrap(),
        }
    }

    fn json(&self, line: &str) -> (u8, Value) {
        let printed = self.run(&format!("{line} --json"), "");
        (printed.code, serde_json::from_str(&printed.out).unwrap())
    }

    /// Fills in a sample the way a person or an agent would.
    fn answer(csv: &str) -> String {
        let mut lines = csv.lines();
        let mut filled = format!("{}\n", lines.next().unwrap());
        for line in lines {
            let columns: Vec<_> = line.split(',').collect();
            let [load, idle, given] = columns.as_slice() else {
                panic!("unexpected row {line}")
            };
            let overloaded = load.parse::<f32>().unwrap() > 6.0 && *idle == "0";
            // The law about idle machines has been applied already.
            assert_eq!(given.is_empty(), *idle == "0", "{line}");
            filled += &format!("{load},{idle},{overloaded}\n");
        }
        filled
    }

    fn label(&self, count: usize) {
        let csv = self.run(&format!("sample overloaded -n {count}"), "").out;
        let printed = self.run("label overloaded -", &Self::answer(&csv));
        assert_eq!(printed.code, 0, "{}", printed.hints);
    }
}

#[test]
fn the_commands_lead_from_nothing_to_frozen_weights() {
    let lab = Lab::new();
    let (code, status) = lab.json("status");
    assert_eq!(code, 0);
    assert_eq!(status["functions"][0]["state"], "not frozen");
    assert_eq!(
        status["functions"][0]["next"],
        "cargo nemalite sample overloaded"
    );
    assert_eq!(status["functions"][0]["inputs"][0]["max"], 10);
    assert_eq!(lab.run("freeze", "").code, 1);
    assert_eq!(lab.run("check", "").code, 1);

    let sample = lab.run("sample overloaded -n 40", "");
    assert_eq!(sample.out.lines().count(), 41);
    assert!(sample.out.starts_with("load,idle,=result\n"));
    assert!(sample.hints.contains(SPEC.behavior));

    lab.label(200);
    let (code, frozen) = lab.json("freeze overloaded");
    assert_eq!(code, 0, "{frozen:#}");
    assert_eq!(frozen["functions"][0]["labels"], 200);

    assert_eq!(lab.run("check", "").code, 0);
    assert!(
        lab.run("status", "")
            .out
            .contains("tests::overloaded: frozen")
    );

    let (_, answer) = lab.json("call overloaded idle=false load=9.5");
    assert!(answer["output"]["result"].as_f64().unwrap() > 0.5);
    let text = lab.run("call overloaded 9.5 true", "").out;
    assert!(text.starts_with("result: false ("), "{text}");
}

#[test]
fn samples_are_new_every_time_and_easy_to_read() {
    let lab = Lab::new();
    lab.label(50);
    let store = FsArtifactStore::rooted_at(lab.folder.path());
    let known = crate::ports::ArtifactStore::load_labels(&store, &SPEC).unwrap();
    assert_eq!(known.len(), 50);
    for line in lab.run("sample overloaded -n 50", "").out.lines().skip(1) {
        let load = line.split(',').next().unwrap();
        assert!(load.len() <= 4, "{load}");
        let idle: f32 = line.split(',').nth(1).unwrap().parse().unwrap();
        assert!(!known.contains(&[load.parse().unwrap(), idle]));
    }
}

#[test]
fn check_notices_what_changed_after_freezing() {
    let mut lab = Lab::new();
    lab.label(200);
    assert_eq!(lab.run("freeze", "").code, 0);

    // Somebody corrects a label and forgets the rest.
    let corrected = "load,idle,=result\n6.6,0,0\n";
    let printed = lab.run("label overloaded -", corrected);
    assert!(printed.out.contains("201 in total") || printed.out.contains("1 changed"));
    let printed = lab.run("check", "");
    assert_eq!(printed.code, 1);
    assert!(printed.out.contains("other weights"), "{}", printed.out);
    assert_eq!(lab.run("freeze", "").code, 0);
    assert_eq!(lab.run("check", "").code, 0);

    // Somebody adds a law the network doesn't know about.
    let law = Law::when(at_least("load", 3.0)).and(nemalite::law::is_not("idle"));
    lab.task.laws.push(law.returns(false).into());
    lab.task.eval_suite.remove(0);
    let (code, answer) = lab.json("check");
    assert_eq!(code, 1);
    assert_eq!(answer["functions"][0]["state"], "broken");
}

#[test]
fn check_wants_to_know_where_weights_come_from() {
    let lab = Lab::new();
    lab.label(200);
    assert_eq!(lab.run("freeze", "").code, 0);

    // Somebody commits the weights and forgets the labels.
    std::fs::remove_dir_all(lab.folder.path().join(".seams/labels")).unwrap();
    let printed = lab.run("check", "");
    assert_eq!(printed.code, 1, "{}", printed.out);
    assert!(
        printed.out.contains("no labels are recorded") && printed.out.contains("--without-labels")
    );
    assert_eq!(lab.run("check --without-labels", "").code, 0);
}

#[test]
fn failing_cases_say_what_to_do() {
    let mut lab = Lab::new();
    // Contradicts its neighbours, so no amount of training helps.
    lab.task.eval_suite.push(RawCase {
        input: vec![5.0, 0.0],
        expected: vec![1.0],
    });
    lab.label(100);
    let printed = lab.run("freeze", "");
    assert_eq!(printed.code, 1);
    assert!(
        printed.out.contains("1 of 3 eval cases fail"),
        "{}",
        printed.out
    );
    assert!(
        printed
            .out
            .contains("load=5 idle=false should give result=true")
    );
    assert!(printed.out.contains("--near-failures"));

    let near = lab.run("sample overloaded --near-failures -n 10", "").out;
    for line in near.lines().skip(1) {
        let load: f32 = line.split(',').next().unwrap().parse().unwrap();
        assert!((4.4..=5.6).contains(&load), "{line}");
    }
}

#[test]
fn a_law_beats_a_label() {
    let lab = Lab::new();
    let printed = lab.run("label overloaded -", "load,idle,=result\n9,1,1\n");
    assert!(
        printed.out.contains("1 contradict a law"),
        "{}",
        printed.out
    );
}

#[test]
fn mistakes_are_explained() {
    let lab = Lab::new();
    for (line, code, hint) in [
        ("frieze", 2, "no command `frieze`"),
        ("sample", 2, "needs a function: tests::overloaded"),
        (
            "sample overload",
            2,
            "no function `overload`, only tests::overloaded",
        ),
        ("sample overloaded -n none", 2, "needs a number"),
        ("sample overloaded --fast", 2, "no option `--fast`"),
        ("label overloaded", 2, "needs a CSV file"),
        ("label overloaded nowhere.csv", 1, "nowhere.csv: "),
        ("call overloaded 1", 2, "the input needs load, idle"),
        ("call overloaded 1 maybe", 2, "`maybe` is not a number"),
        ("call overloaded 1 0", 1, "no frozen weights"),
    ] {
        let printed = lab.run(line, "");
        assert_eq!(printed.code, code, "{line}");
        assert!(printed.hints.contains(hint), "{line}: {}", printed.hints);
        let (json_code, json) = lab.json(line);
        assert_eq!(json_code, code);
        assert_eq!(json["ok"], false);
    }
    let blank = lab.run("label overloaded -", "load,idle,=result\n1,0,\n");
    assert!(blank.hints.contains("line 2 has no label"));
    assert_eq!(lab.run("--help", "").code, 0);
}

#[test]
fn labels_survive_a_round_trip() {
    let mut labels = LabelSet::default();
    labels.insert(RawSample::new([0.5, 1.0], [0.0]));
    assert!(labels.contains(&[0.5, 1.0]) && !labels.contains(&[0.5, 0.0]));
}

#[test]
fn watch_draws_what_the_running_program_noted() {
    use crate::domain::Progress;
    use crate::ports::ArtifactStore;

    let lab = Lab::new();
    let nothing = lab.run("watch", "");
    assert_eq!(nothing.code, 0);
    assert!(
        nothing.out.contains("record_progress: true"),
        "{}",
        nothing.out
    );

    let store = FsArtifactStore::rooted_at(lab.folder.path());
    for (samples, agreement, eval_loss) in
        [(0, None, 0.7), (40, Some(0.5), 0.1), (80, Some(0.95), 0.01)]
    {
        let progress = Progress {
            samples,
            agreement,
            eval_loss,
            pass_rate: 1.0,
            event: (samples == 80).then(|| "froze new weights".to_owned()),
        };
        store.note_progress(&SPEC, &progress, samples == 0).unwrap();
    }
    let drawn = lab.run("watch overloaded", "").out;
    for part in [
        "80 live inputs",
        "last 500: 95.0%",
        "eval loss: 0.0100",
        "after 80: froze new weights",
    ] {
        assert!(drawn.contains(part), "{part} is missing in\n{drawn}");
    }
    let (code, json) = lab.json("watch");
    assert_eq!(code, 0);
    assert_eq!(
        json["functions"][0]["progress"][0]["agreement"],
        Value::Null
    );
    assert_eq!(json["functions"][0]["progress"][2]["samples"], 80);
}

#[test]
fn a_function_without_a_size_says_how_it_found_one() {
    use nemalite::domain::Hidden;

    let mut lab = Lab::new();
    lab.task.spec.hidden = Hidden::Grown;
    lab.label(200);
    let printed = lab.run("freeze", "");
    assert_eq!(printed.code, 0, "{}", printed.out);
    assert!(printed.out.contains("its shape is 2 → "), "{}", printed.out);
    assert!(printed.out.contains("found it in "), "{}", printed.out);

    let (code, checked) = lab.json("check");
    assert_eq!(code, 0, "{checked:#}");
    let shape = checked["functions"][0]["shape"].as_array().unwrap();
    assert_eq!((&shape[0], shape.last().unwrap()), (&json!(2), &json!(1)));
}

#[test]
fn a_table_that_was_edited_replaces_the_labels() {
    let lab = Lab::new();
    lab.run(
        "label overloaded -",
        "load,idle,=result\n1,0,0\n2,0,0\n9,0,0\n",
    );
    let table = lab.run("labels overloaded", "").out;
    assert_eq!(table, "load,idle,=result\n1,0,0\n2,0,0\n9,0,0\n");

    let edited = table.replace("2,0,0\n", "").replace("9,0,0", "9,0,1") + "7,0,1\n";
    let printed = lab.run("label overloaded - --replace", &edited);
    let first = printed.out.lines().next().unwrap();
    assert_eq!(first, "1 label added, 1 changed, 1 removed, 3 in total");
    let table = lab.run("labels overloaded", "").out;
    assert_eq!(table, "load,idle,=result\n1,0,0\n7,0,1\n9,0,1\n");
}

#[test]
fn goals_are_reported_and_noted() {
    use nemalite::goal::{false_alarms, misses};

    let mut lab = Lab::new();
    lab.task.goals = vec![
        misses().at_most(0.2).named("few_misses"),
        false_alarms().minimize().named("few_alarms"),
    ];
    lab.label(200);
    let printed = lab.run("freeze", "");
    assert_eq!(printed.code, 0, "{}", printed.out);
    for text in [
        "few_misses: ",
        ", at most 20%",
        "few_alarms: ",
        "without the goals ",
    ] {
        assert!(printed.out.contains(text), "{text}: {}", printed.out);
    }
    let lockfile = std::fs::read_to_string(lab.folder.path().join("nemalite.lock")).unwrap();
    assert!(lockfile.contains("few_alarms: "), "{lockfile}");
    let (code, json) = lab.json("status");
    assert_eq!(
        (
            code,
            json["functions"][0]["goals"].as_array().unwrap().len()
        ),
        (0, 2)
    );
    assert_eq!(lab.run("check", "").code, 0);

    // Half of the machines would have to be overloaded for that.
    lab.task.goals = vec![misses().at_least(0.9).named("strange")];
    let (code, json) = lab.json("freeze");
    let problem = json["functions"][0]["problems"][0].as_str().unwrap();
    assert!(problem.starts_with("goal strange: "), "{problem}");
    assert_eq!(code, 1);
}

#[cfg(not(feature = "sealed"))]
#[test]
fn without_the_feature_nothing_sealed_is_written() {
    let mut lab = Lab::new();
    lab.task.spec.sealed = true;
    let printed = lab.run("label overloaded -", "load,idle,=result\n1,0,0\n");
    assert_eq!(printed.code, 1);
    assert!(
        printed.hints.contains("need the feature `sealed`"),
        "{}",
        printed.hints
    );
    assert_eq!(std::fs::read_dir(lab.folder.path()).unwrap().count(), 0);
}

#[cfg(feature = "sealed")]
mod sealed {
    use super::*;

    /// All tests of a process share one key.
    fn with_key() {
        let _ = nemalite::sealed::set_key(nemalite::sealed::Key::from_bytes([7; 32]));
    }

    impl Lab {
        fn files(&self) -> Vec<String> {
            let mut files = Vec::new();
            for folder in ["artifacts", "labels", "proofs"] {
                let path = self.folder.path().join(".seams").join(folder);
                for file in std::fs::read_dir(path).into_iter().flatten().flatten() {
                    files.push(format!("{folder}/{}", file.file_name().to_string_lossy()));
                }
            }
            files.sort();
            files
        }
    }

    #[test]
    fn sealing_takes_away_what_was_readable() {
        with_key();
        let mut lab = Lab::new();
        lab.label(80);
        assert_eq!(lab.run("freeze", "").code, 0);
        let proof = FsArtifactStore::rooted_at(lab.folder.path()).save_proof(&SPEC, "x");
        proof.unwrap();
        let name = SPEC.hash;
        assert_eq!(
            lab.files(),
            [
                format!("artifacts/{name}.bin"),
                format!("labels/{name}.csv"),
                format!("proofs/{name}.lean"),
            ]
        );
        let (table, open) = (lab.run("labels overloaded", "").out, weights(&lab));

        lab.task.spec.sealed = true;
        let printed = lab.run("status", "");
        assert!(printed.out.contains("not frozen"), "{}", printed.out);
        let printed = lab.run("freeze", "");
        assert_eq!(printed.code, 0, "{}", printed.out);
        assert!(
            printed.out.contains("still in the history"),
            "{}",
            printed.out
        );
        assert_eq!(
            lab.files(),
            [
                format!("artifacts/{name}.sealed"),
                format!("labels/{name}.sealed"),
            ]
        );
        assert_eq!(lab.run("labels overloaded", "").out, table);
        assert_eq!(lab.run("check", "").code, 0);
        assert!(!lab.run("freeze", "").out.contains("still in the history"));
        // The same labels, but the key has a say in the training.
        assert_ne!(weights(&lab), open);

        // And back.
        lab.task.spec.sealed = false;
        assert_eq!(lab.run("freeze", "").code, 0);
        assert_eq!(lab.run("labels overloaded", "").out, table);
        assert_eq!(weights(&lab), open);
        assert_eq!(lab.files().len(), 2);
    }

    fn weights(lab: &Lab) -> nemalite::WeightArtifact {
        let store = FsArtifactStore::rooted_at(lab.folder.path());
        let weights = crate::ports::ArtifactStore::load(&store, &lab.task.spec);
        weights.unwrap().unwrap()
    }

    #[test]
    fn two_versions_of_the_labels_are_a_question() {
        with_key();
        let mut lab = Lab::new();
        let csv = "load,idle,=result\n1,0,0\n";
        lab.task.spec.sealed = true;
        lab.run("label overloaded -", csv);
        let path = format!(".seams/labels/{}.csv", SPEC.hash);
        std::fs::write(lab.folder.path().join(path), csv).unwrap();
        let printed = lab.run("labels overloaded", "");
        assert_eq!(printed.code, 1);
        assert!(printed.hints.contains("delete one"), "{}", printed.hints);
    }

    #[test]
    fn proofs_would_tell() {
        with_key();
        let mut spec = SPEC;
        spec.sealed = true;
        let folder = tempfile::tempdir().unwrap();
        let refused = FsArtifactStore::rooted_at(folder.path()).save_proof(&spec, "x");
        assert!(refused.is_err());
    }

    #[test]
    fn keys_are_new_every_time() {
        let lab = Lab::new();
        let [one, two] = [(), ()].map(|()| lab.run("key", "").out);
        assert_ne!(one, two);
        assert!(one.trim().parse::<nemalite::sealed::Key>().is_ok());
    }
}
