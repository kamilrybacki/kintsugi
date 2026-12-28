use std::collections::VecDeque;

use nemalite::feedback::Report;

use super::{LabelSet, RawSample};

/// The labels shadow mode works with: recorded ones, and live ones in the order they arrived.
///
/// Of the live ones it forgets the oldest, so that a process can run for months. Recorded ones may
/// have been reviewed by people, so they stay and win against live ones, unless those are from a
/// source that is trusted more.
#[derive(Clone, Debug)]
pub struct History {
    recorded: LabelSet,
    live: VecDeque<RawSample>,
    /// Decisions with nothing but a score. They only say something together.
    scores: VecDeque<Report>,
    capacity: usize,
}

impl History {
    /// Remembers `recorded` and the last `capacity` live samples, but at least one.
    pub fn new(recorded: LabelSet, capacity: usize) -> Self {
        Self {
            recorded,
            live: VecDeque::new(),
            scores: VecDeque::new(),
            capacity: capacity.max(1),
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
        self.live.push_back(sample);
    }

    /// Remembers a decision with a score, as long as it remembers labels.
    pub fn push_score(&mut self, report: Report) {
        if self.scores.len() == self.capacity {
            self.scores.pop_front();
        }
        self.scores.push_back(report);
    }

    /// Decisions with a score, oldest first.
    pub fn scores(&self) -> Vec<Report> {
        self.scores.iter().cloned().collect()
    }

    /// Everything it remembers, except for scores. If an input was labelled more than once, the newest label counts.
    pub fn labels(&self) -> LabelSet {
        self.collect(self.live.len(), &LabelSet::default())
    }

    /// The newest `count` live samples without a recorded label, and all labels for other inputs
    /// that came before them.
    pub fn hold_out(&self, count: usize) -> (Vec<RawSample>, LabelSet) {
        let end = self.live.len().saturating_sub(count);
        let newest = self.live.range(end..);
        let newest: Vec<_> = newest
            .filter(|sample| !self.recorded.contains(&sample.input))
            .cloned()
            .collect();
        let mut held_out = LabelSet::default();
        for sample in &newest {
            held_out.insert(sample.clone());
        }
        (newest, self.collect(end, &held_out))
    }

    /// All recorded labels, and the first `end` live ones without inputs that are in `except`.
    fn collect(&self, end: usize, except: &LabelSet) -> LabelSet {
        let mut labels = self.recorded.clone();
        for sample in self.live.range(..end).rev() {
            if !except.contains(&sample.input) {
                labels.insert(sample.clone());
            }
        }
        labels
    }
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
}
