use super::{EncodedSample, Source};

/// The most recent samples seen in shadow mode.
///
/// Training only on the latest input would make the network forget everything before it.
///
/// If two sources contradict each other about the same input, only the one that is trusted more is in here.
#[derive(Clone, Debug)]
pub struct ReplayBuffer {
    samples: Vec<EncodedSample>,
    /// Who has said so, in the same order.
    sources: Vec<Source>,
    capacity: usize,
    /// Slot to overwrite next once the buffer is full.
    oldest: usize,
}

impl ReplayBuffer {
    /// # Panics
    /// If `capacity` is zero.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "a replay buffer needs room for something");
        Self {
            samples: Vec::new(),
            sources: Vec::new(),
            capacity,
            oldest: 0,
        }
    }

    /// Adds a sample, unless there is one for the same input from a source that is trusted more. Those from
    /// sources that are trusted less make way. The same source may repeat itself: what is said more often
    /// counts more.
    pub fn push(&mut self, sample: EncodedSample, source: Source) {
        let others = self.samples.iter().zip(&self.sources);
        let mut others = others.filter(|(one, by)| **by != source && one.input == sample.input);
        // They can't come from both sides, because one of them would have made way.
        match others.next().map(|(_, by)| *by > source) {
            Some(true) => return,
            Some(false) => self.forget(&sample.input),
            None => {}
        }
        if self.samples.len() < self.capacity {
            self.samples.push(sample);
            self.sources.push(source);
        } else {
            self.samples[self.oldest] = sample;
            self.sources[self.oldest] = source;
            self.oldest = (self.oldest + 1) % self.capacity;
        }
    }

    fn forget(&mut self, input: &[f32]) {
        // There is room at the end afterwards, so that's where the newest has to be.
        self.samples.rotate_left(self.oldest);
        self.sources.rotate_left(self.oldest);
        self.oldest = 0;
        let mut stays = self.samples.iter().map(|one| one.input != input);
        self.sources.retain(|_| stays.next() == Some(true));
        self.samples.retain(|one| one.input != input);
    }

    /// In no particular order.
    pub fn samples(&self) -> &[EncodedSample] {
        &self.samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(input: usize, target: f32) -> EncodedSample {
        EncodedSample {
            input: vec![input as f32],
            target: vec![target],
            stakes: vec![],
            origin: 0,
        }
    }

    fn kept(buffer: &ReplayBuffer) -> Vec<(f32, f32)> {
        let samples = buffer.samples().iter();
        let mut kept: Vec<_> = samples.map(|one| (one.input[0], one.target[0])).collect();
        kept.sort_by(|a, b| a.partial_cmp(b).unwrap());
        kept
    }

    #[test]
    fn keeps_the_most_recent_samples() {
        let mut buffer = ReplayBuffer::new(3);
        for i in 0..8 {
            buffer.push(sample(i, 0.0), Source::Unsaid);
        }
        assert_eq!(kept(&buffer), [(5.0, 0.0), (6.0, 0.0), (7.0, 0.0)]);
    }

    #[test]
    fn whoever_knows_better_wins() {
        let mut buffer = ReplayBuffer::new(4);
        for input in [9, 1, 2, 1, 3] {
            buffer.push(sample(input, 0.0), Source::Unsaid);
        }
        buffer.push(sample(1, 1.0), Source::Person);
        assert_eq!(kept(&buffer), [(1.0, 1.0), (2.0, 0.0), (3.0, 0.0)]);
        // The teacher and even feedback can say what they want.
        buffer.push(sample(1, 0.0), Source::Unsaid);
        buffer.push(sample(1, 0.0), Source::Feedback);
        assert_eq!(kept(&buffer).len(), 3);
        // The oldest still goes first.
        buffer.push(sample(4, 0.0), Source::Unsaid);
        buffer.push(sample(5, 0.0), Source::Unsaid);
        let expected = [(1.0, 1.0), (3.0, 0.0), (4.0, 0.0), (5.0, 0.0)];
        assert_eq!(kept(&buffer), expected);
        // Repeating the same is fine, that's how often something was right.
        buffer.push(sample(1, 1.0), Source::Person);
        assert_eq!(kept(&buffer)[..2], [(1.0, 1.0), (1.0, 1.0)]);
    }
}
