use nemalite::FunctionSpec;
use nemalite::domain::{Condition, FeatureKind, RawCase, RawGoal, RawLaw};

use super::{EvalSuite, EvalSuiteError, RawSample};

/// Everything a network has to live up to.
#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    pub spec: FunctionSpec,
    pub suite: EvalSuite,
    laws: Vec<(RawLaw, Region)>,
    goals: Vec<RawGoal>,
}

/// Why no network could ever do this task.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum TaskError {
    #[error(transparent)]
    EvalSuite(#[from] EvalSuiteError),
    #[error("law `{law}`: {source}")]
    Law { law: String, source: LawError },
    #[error("goal `{goal}`: {source}")]
    Goal {
        goal: &'static str,
        source: GoalError,
    },
    #[error("eval case #{index} contradicts the law `{law}`")]
    Contradiction { index: usize, law: String },
}

/// Why a law makes no sense for this function.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum LawError {
    #[error("there is no input called `{0}`")]
    UnknownFeature(&'static str),
    #[error("`{0}` is a flag; use `is` or `is_not`")]
    IsAFlag(&'static str),
    #[error("`{0}` is a number; use `at_least` or `at_most`")]
    IsANumber(&'static str),
    #[error("`{0}` has no declared range, so the law has to give both `at_least` and `at_most`")]
    Unbounded(&'static str),
    #[error("no input can meet all conditions")]
    Impossible,
    #[error("laws can only be stated for functions that return flags")]
    NumericOutput,
}

/// Why a goal makes no sense for this function.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum GoalError {
    #[error(transparent)]
    Condition(LawError),
    #[error("there is no input called `{0}` to weigh the labels by")]
    UnknownWeight(&'static str),
    #[error("a limit or a factor has to be a finite number")]
    NotFinite,
}

/// The part of the input space a law talks about: lower and upper bound of every feature, in
/// network units.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub low: Vec<f32>,
    pub high: Vec<f32>,
}

impl Region {
    pub fn of(spec: &FunctionSpec, law: &RawLaw) -> Result<Self, LawError> {
        if spec
            .outputs
            .iter()
            .any(|output| output.kind != FeatureKind::Flag)
        {
            return Err(LawError::NumericOutput);
        }
        let bounds = |feature: &nemalite::Feature| match feature.kind {
            FeatureKind::Flag => (0.0, 1.0),
            FeatureKind::Range { .. } => (-1.0, 1.0),
            FeatureKind::Real => (f32::NEG_INFINITY, f32::INFINITY),
        };
        let (low, high) = spec.inputs.iter().map(bounds).unzip();
        let mut region = Self { low, high };

        for condition in &law.conditions {
            let name = condition.feature();
            let slot = spec.inputs.iter().position(|feature| feature.name == name);
            let slot = slot.ok_or(LawError::UnknownFeature(name))?;
            let feature = &spec.inputs[slot];
            let is_flag = feature.kind == FeatureKind::Flag;
            match condition {
                Condition::Is(_) | Condition::IsNot(_) if !is_flag => {
                    return Err(LawError::IsANumber(name));
                }
                Condition::AtLeast(..) | Condition::AtMost(..) if is_flag => {
                    return Err(LawError::IsAFlag(name));
                }
                Condition::Is(_) => region.low[slot] = 1.0,
                Condition::IsNot(_) => region.high[slot] = 0.0,
                Condition::AtLeast(_, value) => {
                    region.low[slot] = region.low[slot].max(feature.normalize(*value));
                }
                Condition::AtMost(_, value) => {
                    region.high[slot] = region.high[slot].min(feature.normalize(*value));
                }
            }
        }
        for (slot, feature) in spec.inputs.iter().enumerate() {
            if !(region.low[slot].is_finite() && region.high[slot].is_finite()) {
                return Err(LawError::Unbounded(feature.name));
            }
            if region.low[slot] > region.high[slot] {
                return Err(LawError::Impossible);
            }
        }
        Ok(region)
    }

    /// Whether `input`, given in network units, is part of the region.
    pub fn contains(&self, input: &[f32]) -> bool {
        input
            .iter()
            .zip(self.low.iter().zip(&self.high))
            .all(|(value, (low, high))| (low..=high).contains(&value))
    }
}

impl Task {
    pub fn new(
        spec: FunctionSpec,
        eval_suite: impl IntoIterator<Item = RawCase>,
        laws: impl IntoIterator<Item = RawLaw>,
    ) -> Result<Self, TaskError> {
        let suite = EvalSuite::new(&spec, eval_suite)?;
        let laws = laws
            .into_iter()
            .map(|law| match Region::of(&spec, &law) {
                Ok(region) => Ok((law, region)),
                Err(source) => Err(TaskError::Law {
                    law: law.to_string(),
                    source,
                }),
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (law, region) in &laws {
            for (index, (raw, encoded)) in suite.cases().iter().enumerate() {
                if region.contains(&encoded.input) && raw.target != law.expected {
                    return Err(TaskError::Contradiction {
                        index,
                        law: law.to_string(),
                    });
                }
            }
        }
        Ok(Self {
            spec,
            suite,
            laws,
            goals: Vec::new(),
        })
    }

    /// The same task with something to optimize for.
    pub fn with_goals(
        mut self,
        goals: impl IntoIterator<Item = RawGoal>,
    ) -> Result<Self, TaskError> {
        for goal in goals {
            if let Err(source) = check_goal(&self.spec, &goal) {
                let goal = goal.name;
                return Err(TaskError::Goal { goal, source });
            }
            self.goals.push(goal);
        }
        Ok(self)
    }

    /// Everything to optimize for, and the limits to keep.
    pub fn goals(&self) -> &[RawGoal] {
        &self.goals
    }

    /// Every law with the inputs it applies to.
    pub fn laws(&self) -> &[(RawLaw, Region)] {
        &self.laws
    }

    /// Replaces the label of a sample if a law knows better than the teacher did.
    #[must_use]
    pub fn overrule(&self, sample: &RawSample) -> RawSample {
        let mut sample = sample.clone();
        let input: Vec<_> = (sample.input.iter().zip(self.spec.inputs))
            .map(|(&value, feature)| feature.normalize(value))
            .collect();
        for (law, region) in &self.laws {
            if region.contains(&input) {
                sample.target.clone_from(&law.expected);
            }
        }
        sample
    }
}

fn check_goal(spec: &FunctionSpec, goal: &RawGoal) -> Result<(), GoalError> {
    use nemalite::goal::Aim;

    if let Aim::AtMost(limit) | Aim::AtLeast(limit) = goal.aim
        && !limit.is_finite()
    {
        return Err(GoalError::NotFinite);
    }
    for term in &goal.terms {
        if !term.factor.is_finite() {
            return Err(GoalError::NotFinite);
        }
        if let Some(name) = term.weighted_by
            && !spec.inputs.iter().any(|feature| feature.name == name)
        {
            return Err(GoalError::UnknownWeight(name));
        }
        for condition in &term.conditions {
            let name = condition.feature();
            let feature = (spec.inputs.iter())
                .find(|feature| feature.name == name)
                .ok_or(GoalError::Condition(LawError::UnknownFeature(name)))?;
            let wants_flag = matches!(condition, Condition::Is(_) | Condition::IsNot(_));
            match (wants_flag, feature.kind == FeatureKind::Flag) {
                (true, false) => return Err(GoalError::Condition(LawError::IsANumber(name))),
                (false, true) => return Err(GoalError::Condition(LawError::IsAFlag(name))),
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::SAMPLE_SPEC as SPEC;
    use super::*;
    use nemalite::Feature;
    use nemalite::law::{Conditions, Law, at_least, at_most, is, is_not};

    fn region(conditions: Conditions) -> Result<Region, LawError> {
        Region::of(&SPEC, &conditions.returns(true).into())
    }

    fn case(load: f32, idle: f32, expected: f32) -> RawCase {
        RawCase {
            input: vec![load, idle],
            expected: vec![expected],
        }
    }

    #[test]
    fn conditions_narrow_the_region() {
        let busy = region(Law::when(at_least("load", 7.5)).and(is_not("idle"))).unwrap();
        assert_eq!((busy.low, busy.high), (vec![0.5, 0.0], vec![1.0, 0.0]));
        let any_load = region(Law::when(is("idle"))).unwrap();
        assert_eq!(any_load.low, [-1.0, 1.0]);
        assert!(any_load.contains(&[0.3, 1.0]));
        assert!(!any_load.contains(&[0.3, 0.0]));
    }

    #[test]
    fn laws_that_make_no_sense_are_refused() {
        for (conditions, error) in [
            (Law::when(is("lod")), LawError::UnknownFeature("lod")),
            (Law::when(is("load")), LawError::IsANumber("load")),
            (Law::when(at_most("idle", 0.0)), LawError::IsAFlag("idle")),
            (
                Law::when(at_least("load", 5.0)).and(at_most("load", 4.0)),
                LawError::Impossible,
            ),
            (
                Law::when(is("idle")).and(is_not("idle")),
                LawError::Impossible,
            ),
        ] {
            assert_eq!(region(conditions), Err(error));
        }

        const REAL: &[Feature] = &[Feature::real("x")];
        let spec = FunctionSpec {
            inputs: REAL,
            ..SPEC
        };
        let law = |conditions: Conditions| Region::of(&spec, &conditions.returns(true).into());
        let half_open = Law::when(at_least("x", 1.0));
        assert_eq!(law(half_open.clone()), Err(LawError::Unbounded("x")));
        assert!(law(half_open.and(at_most("x", 2.0))).is_ok());
    }

    #[test]
    fn an_eval_suite_must_not_contradict_a_law() {
        let law = || RawLaw::from(Law::when(is("idle")).returns(false));
        assert!(Task::new(SPEC, [case(9.0, 1.0, 0.0)], [law()]).is_ok());
        let error = Task::new(SPEC, [case(1.0, 0.0, 0.0), case(9.0, 1.0, 1.0)], [law()]);
        assert!(matches!(
            error,
            Err(TaskError::Contradiction { index: 1, .. })
        ));
    }

    #[test]
    fn laws_overrule_the_teacher() {
        let law = Law::when(is("idle")).returns(false).into();
        let task = Task::new(SPEC, [case(1.0, 0.0, 0.0)], [law]).unwrap();
        let mislabelled = RawSample::new([9.0, 1.0], [1.0]);
        assert_eq!(task.overrule(&mislabelled).target, [0.0]);
        let unrelated = RawSample::new([9.0, 0.0], [1.0]);
        assert_eq!(task.overrule(&unrelated), unrelated);
    }

    #[test]
    fn goals_that_make_no_sense_are_refused() {
        use nemalite::goal::{Goal, misses};

        let refused = |goal: Goal<bool>| {
            let task = Task::new(SPEC, [case(1.0, 0.0, 0.0)], []).unwrap();
            match task.with_goals([goal.named("g")]) {
                Err(TaskError::Goal { goal: "g", source }) => source,
                other => panic!("expected an error, got {other:?}"),
            }
        };
        let limit = || misses().at_most(0.1);
        assert!(
            Task::new(SPEC, [case(1.0, 0.0, 0.0)], [])
                .and_then(|task| task.with_goals([limit().named("g")]))
                .is_ok()
        );
        assert_eq!(
            refused(misses().weighted_by("lod").minimize()),
            GoalError::UnknownWeight("lod")
        );
        assert_eq!(
            refused(misses().when(is("load")).minimize()),
            GoalError::Condition(LawError::IsANumber("load"))
        );
        assert_eq!(refused(misses().at_most(f32::NAN)), GoalError::NotFinite);
    }
}
