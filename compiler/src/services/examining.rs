use nemalite::domain::FeatureKind;

use crate::domain::{LabelSet, RawSample, SampleError, Source, Task};
use crate::ports::{TeacherError, TeacherProvider};

/// Labels by people that a judge is asked about at most.
const QUESTIONS: usize = 100;
/// How far off a number may be, as a share of half its range. The same as for eval cases.
const TOLERANCE: f32 = 0.05;

/// How a judge does on questions whose answers are known.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Exam {
    pub questions: usize,
    /// What it got wrong, with the right answer.
    pub wrong: Vec<RawSample>,
}

/// Why a judge could not be examined.
#[derive(Debug, thiserror::Error)]
pub enum ExamError {
    #[error(transparent)]
    Teacher(#[from] TeacherError),
    #[error("the judge returned an invalid answer: {0}")]
    InvalidAnswer(#[from] SampleError),
}

impl Exam {
    /// Share of right answers. Nobody who didn't answer has any.
    pub fn grade(&self) -> f32 {
        if self.questions == 0 {
            return 0.0;
        }
        (self.questions - self.wrong.len()) as f32 / self.questions as f32
    }
}

/// Asks a judge about all eval cases and about inputs that people have labelled, without telling it
/// that the answers are known.
///
/// A judge that gets those wrong would do so with others, too. It has either misunderstood the
/// description, or the description says something else than what people mean.
pub async fn examine(
    judge: &impl TeacherProvider,
    task: &Task,
    labels: &LabelSet,
) -> Result<Exam, ExamError> {
    let by_people = || {
        labels
            .samples()
            .filter(|one| one.source >= Source::Feedback)
    };
    // Evenly spread over all of them.
    let stride = by_people().count().div_ceil(QUESTIONS).max(1);
    let cases = task.suite.cases().iter().map(|(case, _)| case.clone());
    let questions: Vec<_> = cases
        .chain(by_people().step_by(stride).map(|one| task.overrule(one)))
        .collect();
    let inputs: Vec<_> = questions.iter().map(|one| one.input.clone()).collect();
    let answers = judge.label(&task.spec, &inputs).await?.samples;
    answers
        .iter()
        .try_for_each(|answer| answer.encode(&task.spec).map(|_| ()))?;
    Ok(Exam {
        questions: answers.len(),
        wrong: (questions.into_iter().zip(answers))
            .filter(|(question, answer)| !agree(task, &question.target, &answer.target))
            .map(|(question, _)| question)
            .collect(),
    })
}

fn agree(task: &Task, right: &[f32], answer: &[f32]) -> bool {
    let values = task.spec.outputs.iter().zip(right.iter().zip(answer));
    values.into_iter().all(|(feature, (&right, &answer))| {
        let off = (feature.normalize(right) - feature.normalize(answer)).abs();
        match feature.kind {
            FeatureKind::Flag => off == 0.0,
            FeatureKind::Range { .. } | FeatureKind::Real => off <= TOLERANCE,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{MockTeacher, NoTeacher};
    use crate::domain::SAMPLE_SPEC as SPEC;
    use nemalite::domain::RawCase;
    use pollster::block_on;

    #[test]
    fn a_judge_is_asked_what_people_have_answered() {
        let case = RawCase {
            input: vec![9.0, 0.0],
            expected: vec![1.0],
        };
        let task = Task::new(SPEC, [case], []).unwrap();
        let mut labels = LabelSet::default();
        for (load, overloaded, source) in [
            (7.0, 1.0, Source::Person),
            (5.0, 1.0, Source::Person),
            // Not known for sure, so it's no question.
            (4.0, 1.0, Source::Judge),
            (3.0, 1.0, Source::Metric),
        ] {
            labels.insert(RawSample::new([load, 0.0], [overloaded]).by(source));
        }
        let judge = MockTeacher::new(1).with_rule("overloaded", |row| row.number("load") > 6.0);
        let exam = block_on(examine(&judge, &task, &labels)).unwrap();
        assert_eq!((exam.questions, exam.wrong.len()), (3, 1));
        assert_eq!(exam.wrong[0].input, [5.0, 0.0]);
        assert!((exam.grade() - 2.0 / 3.0).abs() < 1e-6);

        let nobody = block_on(examine(&NoTeacher, &task, &labels)).unwrap();
        assert_eq!(nobody.grade(), 0.0);
    }
}
