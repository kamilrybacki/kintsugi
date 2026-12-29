use super::EncodedSample;

/// The most recent samples seen in shadow mode.
///
/// Training only on the latest input would make the network forget everything before it.
#[derive(Clone, Debug)]
pub struct ReplayBuffer {
    samples: Vec<EncodedSample>,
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
            capacity,
            oldest: 0,
        }
    }

    pub fn push(&mut self, sample: EncodedSample) {
        if self.samples.len() < self.capacity {
            self.samples.push(sample);
        } else {
            self.samples[self.oldest] = sample;
            self.oldest = (self.oldest + 1) % self.capacity;
        }
    }

    /// In no particular order.
    pub fn samples(&self) -> &[EncodedSample] {
        &self.samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_most_recent_samples() {
        let mut buffer = ReplayBuffer::new(3);
        for i in 0..8 {
            buffer.push(EncodedSample {
                input: vec![i as f32],
                target: vec![],
                stakes: vec![],
            });
        }
        let mut kept: Vec<_> = buffer.samples().iter().map(|s| s.input[0]).collect();
        kept.sort_by(f32::total_cmp);
        assert_eq!(kept, [5.0, 6.0, 7.0]);
    }
}
