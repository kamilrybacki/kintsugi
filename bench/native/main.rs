//! Written by `native.py`: one function per table, frozen by the program with the feature `learn`, and measured by
//! the one without it.

#[cfg(feature = "learn")]
mod learning {
    use compiler::adapters::{BoundProver, FsArtifactStore, SimpleMlpTrainer};
    use compiler::domain::{EvalReport, EvalSuite, LabelSet, RawSample, Source, Task};
    use compiler::ports::{ArtifactStore, EvalRunner, Provenance};
    use compiler::services::{BuildConfig, Builder};
    use nemalite::{FunctionSpec, WeightArtifact};

    /// Nobody else gets eval cases.
    struct WithoutCases;

    impl EvalRunner for WithoutCases {
        fn evaluate(&self, _: &FunctionSpec, _: &WeightArtifact, suite: &EvalSuite) -> EvalReport {
            EvalReport { cases: suite.cases().len(), loss: 0.0, failures: Vec::new() }
        }
    }

    /// Learns from a file and returns what the network says to these rows.
    pub fn freeze(task: Task, path: &str, rows: &[Vec<f32>]) -> (Vec<i32>, usize) {
        let text = std::fs::read_to_string(path).unwrap();
        let (width, outputs) = (task.spec.inputs.len(), task.spec.outputs.len());
        let mut labels = LabelSet::default();
        for line in text.lines().skip(1) {
            let row: Vec<f32> = line.split(',').map(|value| value.parse().unwrap()).collect();
            let class = row[width] as usize;
            let right = match outputs {
                1 => vec![class as f32],
                _ => (0..outputs).map(|i| f32::from(u8::from(i == class))).collect(),
            };
            labels.observe(RawSample::new(&row[..width], right).by(Source::Metric));
        }
        let builder = Builder {
            trainer: &SimpleMlpTrainer::default(),
            evaluator: &WithoutCases,
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        };
        let weights = builder.build(&task, &labels).unwrap();
        let provenance = Provenance { labels: labels.len(), eval_cases: 2, laws: 0 };
        FsArtifactStore::default().save(&task.spec, &weights, provenance).unwrap();
        let (mut hidden, mut answer) = (vec![0.0; weights.shape.hidden], vec![0.0; outputs]);
        let ask = |row: &Vec<f32>| {
            let input: Vec<_> = task.spec.inputs.iter().zip(row).map(|(f, v)| f.normalize(*v)).collect();
            weights.network().forward(&input, &mut hidden, &mut answer);
            match answer[..] {
                [yes] => i32::from(yes > 0.5),
                _ => (1..outputs).fold(0, |best, i| if answer[i] > answer[best] { i } else { best }) as i32,
            }
        };
        (rows.iter().map(ask).collect(), 4 * weights.params.len())
    }
}

fn floats(path: &str, width: usize) -> Vec<Vec<f32>> {
    let bytes = std::fs::read(path).unwrap();
    let all: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    all.chunks_exact(width).map(<[f32]>::to_vec).collect()
}

macro_rules! work {
    ($module:ident, $decide:ident, $ask:ident, $folder:ident, $name:ident, $table:literal) => {{
        let width = <$module::Row as nemalite::FeatureEncode>::FEATURES.len();
        let rows = floats(&format!("{}/{}.f32", $folder, $table), width);
        let answers = format!("{}/{}.answers", $folder, $name);
        #[cfg(feature = "learn")]
        {
            let task = $module::$decide::unfreeze().task();
            let task = compiler::domain::Task::new(task.spec, task.eval_suite, task.laws).unwrap();
            let (said, bytes) = learning::freeze(task, &format!("{}/{}.csv", $folder, $table), &rows);
            println!("{} {bytes}", $name);
            let said: Vec<_> = said.iter().map(i32::to_string).collect();
            std::fs::write(answers, said.join("\n")).unwrap();
        }
        #[cfg(not(feature = "learn"))]
        {
            let rows: Vec<_> = rows.iter().map(|row| $module::read(row)).collect();
            let (mut best, mut sum) = (f64::MAX, 0);
            for _ in 0..20 {
                let start = std::time::Instant::now();
                for row in &rows {
                    sum += $module::$ask(row);
                }
                best = best.min(start.elapsed().as_nanos() as f64 / rows.len() as f64);
            }
            std::hint::black_box(sum);
            let expected = std::fs::read_to_string(answers).unwrap();
            let expected = expected.lines().map(|line| line.parse::<i32>().unwrap());
            let same = rows.iter().zip(expected).filter(|(row, right)| $module::$ask(row) == *right).count();
            println!("{best:.2} {}", same as f64 / rows.len() as f64);
        }
    }};
}

fn main() {
    let words: Vec<_> = std::env::args().skip(1).collect();
    for name in &words[1..] {
        one(&words[0], name);
    }
}
