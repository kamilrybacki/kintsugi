use std::fmt::Write;

/// How a function was doing at one moment in shadow mode.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Progress {
    /// Live inputs learned from.
    pub samples: u64,
    /// Share of recent live inputs answered like the teacher, before learning from them.
    pub agreement: Option<f32>,
    pub eval_loss: f32,
    pub pass_rate: f32,
    /// Something worth knowing, such as new weights.
    pub event: Option<String>,
}

pub const PROGRESS_HEADER: &str = "samples,agreement,eval_loss,pass_rate,event";

impl Progress {
    pub fn to_csv(&self) -> String {
        let mut line = format!("{},", self.samples);
        if let Some(agreement) = self.agreement {
            let _ = write!(line, "{agreement}");
        }
        let event = self.event.as_deref().unwrap_or_default();
        let _ = write!(line, ",{},{},", self.eval_loss, self.pass_rate);
        line.push_str(&event.replace(['\n', '\r'], " "));
        line
    }

    /// `None` for the header and for lines that are still being written.
    pub fn from_csv(line: &str) -> Option<Self> {
        let mut parts = line.splitn(5, ',');
        let mut next = || parts.next();
        Some(Self {
            samples: next()?.parse().ok()?,
            agreement: match next()? {
                "" => None,
                value => Some(value.parse().ok()?),
            },
            eval_loss: next()?.parse().ok()?,
            pass_rate: next()?.parse().ok()?,
            event: Some(next()?.to_owned()).filter(|event| !event.is_empty()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn survives_a_round_trip() {
        let progress = Progress {
            samples: 40,
            agreement: Some(0.975),
            eval_loss: 0.5,
            pass_rate: 1.0,
            event: Some("kept the old weights: 1 of 5 eval cases fail, sorry".into()),
        };
        assert_eq!(Progress::from_csv(&progress.to_csv()), Some(progress));
        let start = Progress::default();
        assert_eq!(Progress::from_csv(&start.to_csv()), Some(start));
        assert_eq!(Progress::from_csv(PROGRESS_HEADER), None);
        assert_eq!(Progress::from_csv("40,0.9"), None);
    }
}
