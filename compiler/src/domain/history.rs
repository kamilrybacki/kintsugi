use std::cell::OnceCell;
use std::collections::{BTreeMap, VecDeque};

use nemalite::feedback::Report;

use super::{LabelSet, RawSample, Rng, Source};

/// The labels shadow mode works with: recorded ones, and live ones in the order they arrived.
///
/// Of the live ones it forgets the oldest, so that a process can run for months. Recorded ones may
/// have been reviewed by people, so they stay and win against live ones, unless those are from a
/// source that is trusted more.
///
/// It may also leave labels out that no longer hold, see [`go_by`](Self::go_by). They stay around, because
/// next time they may be worth something again.
#[derive(Clone, Debug)]
pub struct History {
    recorded: LabelSet,
    live: VecDeque<RawSample>,
    /// Decisions with nothing but a score. They only say something together.
    scores: VecDeque<Report>,
    capacity: usize,
    current: Current,
}

/// What still holds of a [`History`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Current {
    /// How many of the newest facts.
    pub facts: usize,
    /// How many of the newest scores that can be compared.
    pub scores: usize,
    /// What isn't a fact only counts if its source is trusted at least as much as this one.
    pub opinions: Source,
}

impl Current {
    pub const ALL: Self = Self {
        facts: usize::MAX,
        scores: usize::MAX,
        opinions: Source::Unsaid,
    };
}

impl History {
    /// Remembers `recorded` and the last `capacity` live samples, but at least one.
    pub fn new(recorded: LabelSet, capacity: usize) -> Self {
        Self {
            recorded,
            live: VecDeque::new(),
            scores: VecDeque::new(),
            capacity: capacity.max(1),
            current: Current::ALL,
        }
    }

    /// Number of live samples it remembers.
    pub fn live(&self) -> usize {
        self.live.len()
    }

    pub fn push(&mut self, sample: RawSample) {
        if self.live.len() == self.capacity {
            self.live.pop_front();
        }
        if sample.source.is_fact() {
            self.current.facts = self.current.facts.saturating_add(1);
        }
        self.live.push_back(sample);
    }

    /// Remembers a decision with a score, as long as it remembers labels.
    pub fn push_score(&mut self, report: Report) {
        if self.scores.len() == self.capacity {
            self.scores.pop_front();
        }
        if report.chance < 1.0 {
            self.current.scores = self.current.scores.saturating_add(1);
        }
        self.scores.push_back(report);
    }

    /// Decisions with a score, oldest first, also those that no longer hold.
    pub fn scores(&self) -> Vec<Report> {
        self.scores.iter().cloned().collect()
    }

    pub fn current(&self) -> Current {
        self.current
    }

    /// From now on, [`labels`](Self::labels) and [`hold_out`](Self::hold_out) leave out what no longer
    /// holds. What comes in later does hold.
    pub fn go_by(&mut self, current: Current) {
        self.current = current;
    }

    /// All facts from the oldest to the newest, also those that no longer hold. What a person has said
    /// about an input is not among them, because it always holds.
    pub fn facts(&self) -> Vec<RawSample> {
        self.facts_until(self.live.len())
    }

    fn facts_until(&self, end: usize) -> Vec<RawSample> {
        let is_open = |one: &&RawSample| {
            one.source.is_fact() && self.recorded.source_of(&one.input) != Some(Source::Person)
        };
        let live = self.live.range(..end).filter(is_open);
        let heard: LabelSet = live.clone().cloned().collect();
        let recorded = self.recorded.samples().filter(is_open);
        let recorded = recorded.filter(|one| !heard.contains(&one.input));
        let mut facts: Vec<_> = recorded.cloned().collect();
        // Nobody knows which of the recorded ones came first. In the order of their inputs, the newer half
        // would be a certain kind of input.
        Rng::seeded(facts.len() as u64).shuffle(&mut facts);
        facts.extend(live.cloned());
        facts
    }

    /// Everything that holds, except for scores. If an input was labelled more than once, the newest label
    /// counts, and of facts the one that was heard most often.
    pub fn labels(&self) -> LabelSet {
        self.collect(self.live.len(), &LabelSet::default())
    }

    /// Which of these labels nobody should learn from, because somebody who knows better has said something
    /// about the same input that still holds.
    pub fn outranked(&self, new: &[RawSample]) -> Vec<bool> {
        let labels = OnceCell::new();
        let is_outranked = |one: &RawSample| {
            let recorded = self.recorded.source_of(&one.input).into_iter();
            let recorded = recorded.filter(|by| *by > one.source);
            // In this order, because most labels are from the same source and there are a lot of them.
            let is_better =
                |other: &&RawSample| other.source > one.source && other.input == one.input;
            let live = self.live.iter().filter(is_better);
            let mut is_fact = false;
            for source in recorded.chain(live.map(|other| other.source)) {
                match source {
                    Source::Person => return true,
                    fact if fact.is_fact() => is_fact = true,
                    opinion if opinion >= self.current.opinions => return true,
                    _ => {}
                }
            }
            // Only after the world has changed is there a need to look which facts still hold.
            let all_hold = self.current.facts == usize::MAX;
            let known = || labels.get_or_init(|| self.labels()).source_of(&one.input);
            is_fact && (all_hold || known() > Some(one.source))
        };
        new.iter().map(is_outranked).collect()
    }

    /// The newest `count` live samples, and all labels for other inputs that came before them. Those are left
    /// out that lose against a recorded label or one from a source that is trusted more.
    pub fn hold_out(&self, count: usize) -> (Vec<RawSample>, LabelSet) {
        let end = self.live.len().saturating_sub(count);
        let newest = self.live.range(end..);
        let newest: Vec<_> = newest
            .filter(|one| self.recorded.source_of(&one.input) < Some(one.source))
            .cloned()
            .collect();
        // Nobody is graded on what somebody else knows better.
        let outranked = self.outranked(&newest);
        let newest = newest.into_iter().zip(outranked);
        let newest: Vec<_> = newest.filter(|(_, is)| !is).map(|(one, _)| one).collect();
        let held_out = newest.iter().cloned().collect();
        (newest, self.collect(end, &held_out))
    }

    /// All recorded labels and the first `end` live ones, without inputs that are in `except`.
    fn collect(&self, end: usize, except: &LabelSet) -> LabelSet {
        let holds = |one: &&RawSample| {
            one.source == Source::Person
                || (!one.source.is_fact() && one.source >= self.current.opinions)
        };
        let recorded = self.recorded.samples().filter(holds);
        let recorded = recorded.filter(|one| !except.contains(&one.input));
        let mut labels: LabelSet = recorded.cloned().collect();
        for sample in self.live.range(..end).rev().filter(holds) {
            if !except.contains(&sample.input) {
                labels.insert(sample.clone());
            }
        }
        let facts = self.facts_until(end);
        let later = self.live.range(end..).filter(|one| one.source.is_fact());
        let count = self.current.facts.saturating_sub(later.count());
        let facts = &facts[facts.len().saturating_sub(count)..];
        for sample in in_one_voice(facts) {
            if !except.contains(&sample.input) {
                labels.insert(sample);
            }
        }
        labels
    }
}

/// Makes one label of all facts about the same input: the answer that was right most often, or the average
/// if it's a number. It counts as many times as it was ahead.
fn in_one_voice(facts: &[RawSample]) -> Vec<RawSample> {
    let mut groups: BTreeMap<Vec<u32>, Vec<&RawSample>> = BTreeMap::new();
    for fact in facts {
        let key = fact.input.iter().map(|value| value.to_bits()).collect();
        groups.entry(key).or_default().push(fact);
    }
    let one = |group: Vec<&RawSample>| {
        let source = group.iter().map(|one| one.source).max();
        let mut group = group;
        group.retain(|one| Some(one.source) == source);
        let newest = *group.last().expect("nobody makes an empty group");
        let count = group.len() as f32;
        let is_flag = |value: &f32| *value == 0.0 || *value == 1.0;
        if !group.iter().all(|one| one.target.iter().all(is_flag)) {
            let mean = |i: usize| group.iter().map(|one| one.target[i] / count).sum();
            return RawSample {
                target: (0..newest.target.len()).map(mean).collect(),
                weight: count,
                ..newest.clone()
            };
        }
        let votes = |target: &[f32]| {
            let same = group.iter().filter(|one| one.target == target);
            same.map(|one| one.weight).sum::<f32>()
        };
        // The newest of those that are ahead.
        let first = (group.iter().rev()).fold(newest, |best, one| {
            if votes(&one.target) > votes(&best.target) {
                one
            } else {
                best
            }
        });
        let others = group.iter().filter(|one| one.target != first.target);
        let second = others.map(|one| votes(&one.target)).fold(0.0, f32::max);
        let ahead = votes(&first.target) - second;
        RawSample {
            weight: match first.source {
                // What a metric says is a price.
                Source::Metric => (ahead / count).max(f32::MIN_POSITIVE),
                _ => ahead.max(1.0),
            },
            ..first.clone()
        }
    };
    groups.into_values().map(one).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history(recorded: &[(f32, f32)], live: &[(f32, f32)], capacity: usize) -> History {
        let sample = |&(input, target): &(f32, f32)| RawSample::new([input], [target]);
        let mut labels = LabelSet::default();
        for recorded in recorded {
            labels.insert(sample(recorded));
        }
        let mut history = History::new(labels, capacity);
        for live in live {
            history.push(sample(live));
        }
        history
    }

    fn pairs(labels: &LabelSet) -> Vec<(f32, f32)> {
        let samples = labels.samples();
        samples.map(|s| (s.input[0], s.target[0])).collect()
    }

    #[test]
    fn forgets_the_oldest_live_label_but_no_recorded_one() {
        let history = history(&[(0.0, 1.0)], &[(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)], 2);
        assert_eq!(history.live(), 2);
        assert_eq!(
            pairs(&history.labels()),
            [(0.0, 1.0), (2.0, 0.0), (3.0, 0.0)]
        );
    }

    #[test]
    fn newer_labels_win_and_recorded_ones_beat_them() {
        let history = history(&[(1.0, 7.0)], &[(1.0, 0.0), (2.0, 0.0), (2.0, 1.0)], 9);
        assert_eq!(pairs(&history.labels()), [(1.0, 7.0), (2.0, 1.0)]);
    }

    #[test]
    fn what_is_held_out_is_not_trained_on() {
        let live = [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (1.0, 0.0)];
        let (newest, labels) = history(&[], &live, 9).hold_out(1);
        assert_eq!(newest.len(), 1);
        // 1.0 appears earlier, too, but knowing it by heart must not count.
        assert_eq!(pairs(&labels), [(2.0, 0.0), (3.0, 0.0)]);
    }

    #[test]
    fn recorded_labels_are_never_held_out() {
        let live = [(2.0, 0.0), (1.0, 0.0)];
        let (newest, labels) = history(&[(1.0, 7.0)], &live, 9).hold_out(1);
        assert!(newest.is_empty());
        assert_eq!(pairs(&labels), [(1.0, 7.0), (2.0, 0.0)]);
    }

    #[test]
    fn a_recorded_label_makes_way_for_somebody_who_knows_better() {
        let mut history = history(&[(1.0, 7.0)], &[(2.0, 0.0)], 9);
        history.push(fact(1.0, 3.0));
        let (newest, labels) = history.hold_out(1);
        assert_eq!(newest, [fact(1.0, 3.0)]);
        // The old label must not teach the opposite.
        assert_eq!(pairs(&labels), [(2.0, 0.0)]);
        assert_eq!(pairs(&history.labels()), [(1.0, 3.0), (2.0, 0.0)]);
    }

    #[test]
    fn nobody_is_graded_on_what_somebody_knows_better() {
        let judge = |input: f32| RawSample::new([input], [9.0]).by(Source::Judge);
        // A teacher has labelled 1, a program has said what's right since, and now a judge contradicts it.
        let mut history = history(&[(1.0, 7.0)], &[(3.0, 0.0)], 9);
        history.push(fact(1.0, 3.0));
        history.push(fact(2.0, 3.0));
        history.push(judge(1.0));
        history.push(judge(2.0));
        history.push(judge(4.0));
        let (newest, labels) = history.hold_out(3);
        assert_eq!(newest, [judge(4.0)]);
        // And what is right stays among the lessons.
        assert_eq!(pairs(&labels), [(1.0, 3.0), (2.0, 3.0), (3.0, 0.0)]);
    }

    #[test]
    fn who_knows_better_is_heard_as_long_as_it_holds() {
        let teacher = |input: f32| RawSample::new([input], [0.0]);
        let person = RawSample::new([1.0], [1.0]).by(Source::Person);
        let judge = |input: f32| RawSample::new([input], [1.0]).by(Source::Judge);
        let mut history = History::new([person].into_iter().collect(), 9);
        history.push(fact(2.0, 1.0));
        history.push(fact(3.0, 1.0));
        history.push(judge(4.0));
        history.push(teacher(5.0));
        let new = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0].map(teacher);
        let expected = [true, true, true, true, false, false];
        assert_eq!(history.outranked(&new), expected);
        assert_eq!(
            history.outranked(&[judge(1.0), judge(2.0), judge(4.0)]),
            [true, true, false]
        );
        assert_eq!(
            history.outranked(&[fact(1.0, 0.0), fact(2.0, 0.0)]),
            [true, false]
        );
        // The older of the two facts is from a world that is gone. What a person has said isn't.
        history.go_by(Current {
            facts: 1,
            ..Current::ALL
        });
        let expected = [true, false, true, true, false, false];
        assert_eq!(history.outranked(&new), expected);
    }

    fn fact(input: f32, target: f32) -> RawSample {
        RawSample::new([input], [target]).by(Source::Feedback)
    }

    #[test]
    fn facts_that_no_longer_hold_are_left_out_but_not_lost() {
        let mut history = history(&[(9.0, 1.0)], &[(8.0, 1.0)], 9);
        for input in [1.0, 2.0, 3.0] {
            history.push(fact(input, 0.0));
        }
        history.go_by(Current {
            facts: 1,
            opinions: Source::Judge,
            ..Current::ALL
        });
        assert_eq!(pairs(&history.labels()), [(3.0, 0.0)]);
        // What comes in later holds.
        history.push(fact(4.0, 0.0));
        assert_eq!(pairs(&history.labels()), [(3.0, 0.0), (4.0, 0.0)]);
        assert_eq!(pairs(&history.hold_out(1).1), [(3.0, 0.0)]);
        assert_eq!(history.facts().len(), 4);
        history.go_by(Current::ALL);
        assert_eq!(history.labels().len(), 6);
    }

    #[test]
    fn what_a_person_has_looked_at_always_holds() {
        let person = RawSample::new([1.0], [1.0]).by(Source::Person);
        let recorded = [person, fact(2.0, 0.0)].into_iter().collect();
        let mut history = History::new(recorded, 9);
        history.push(fact(1.0, 0.0));
        history.push(fact(3.0, 0.0));
        assert_eq!(history.facts(), [fact(2.0, 0.0), fact(3.0, 0.0)]);
        history.go_by(Current {
            facts: 0,
            ..Current::ALL
        });
        assert_eq!(pairs(&history.labels()), [(1.0, 1.0)]);
    }

    #[test]
    fn of_contradicting_facts_the_one_that_was_heard_most_often_wins() {
        let mut history = History::new(LabelSet::default(), 9);
        for target in [1.0, 1.0, 1.0, 0.0] {
            history.push(fact(1.0, target));
        }
        history.push(fact(2.0, 1.0));
        history.push(fact(2.0, 0.0));
        history.push(fact(3.0, 0.2));
        history.push(fact(3.0, 0.4));
        let labels = history.labels();
        let labels: Vec<_> = labels
            .samples()
            .map(|one| (one.target[0], one.weight))
            .collect();
        assert_eq!(labels[0], (1.0, 2.0));
        assert_eq!(labels[1], (0.0, 1.0));
        assert!((labels[2].0 - 0.3).abs() < 1e-6 && labels[2].1 == 2.0);
    }
}
