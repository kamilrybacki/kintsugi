//! `kintsugi watch`: how learning in shadow mode is going, drawn with characters.

use std::fmt::Write as _;
use std::thread::sleep;
use std::time::Duration;

use serde_json::{Value, json};

use super::{Answer, Failure, Session};
use crate::domain::{Progress, Task};

const WIDTH: usize = 60;
const HEIGHT: usize = 5;
/// Events to print; `--json` has all of them.
const SHOWN: usize = 4;
const PAUSE: Duration = Duration::from_millis(500);

impl Session<'_> {
    /// On a terminal this goes on until somebody stops it.
    pub(super) fn watch(&mut self, tasks: &[Task]) -> Result<Answer, Failure> {
        loop {
            let answer = self.look(tasks)?;
            if !self.terminal || self.json {
                return Ok(answer);
            }
            // Cursor to the top, then clear what is left of each line and below: no flickering.
            let text = answer.text.replace('\n', "\x1b[K\n");
            let hint = "Ctrl-C stops watching, not the program";
            write!(self.out, "\x1b[H{text}\x1b[K\n{hint}\x1b[J").map_err(Failure::other)?;
            self.out.flush().map_err(Failure::other)?;
            sleep(PAUSE);
        }
    }

    fn look(&self, tasks: &[Task]) -> Result<Answer, Failure> {
        let mut text = String::new();
        let mut functions = Vec::new();
        for task in tasks {
            let progress = self.store.load_progress(&task.spec);
            let progress = progress.map_err(Failure::other)?;
            if !text.is_empty() {
                text.push('\n');
            }
            text += &draw(&task.spec.path(), &progress);
            functions.push(json!({
                "function": task.spec.path(),
                "progress": progress.iter().map(point).collect::<Vec<_>>(),
            }));
        }
        Ok(Answer {
            ok: true,
            text,
            json: json!({ "ok": true, "functions": functions }),
        })
    }
}

fn point(progress: &Progress) -> Value {
    json!({
        "samples": progress.samples,
        "agreement": progress.agreement,
        "eval_loss": progress.eval_loss,
        "pass_rate": progress.pass_rate,
        "event": progress.event,
    })
}

fn draw(function: &str, progress: &[Progress]) -> String {
    let Some(last) = progress.last() else {
        return format!(
            "{function}: nothing to see yet\n  next: start your program in shadow mode, with \
             `record_progress: true` in its `OnlineTuningConfig`\n"
        );
    };
    let mut text = format!(
        "{function}: {} live inputs, {:.1}% of eval cases pass\n",
        last.samples,
        last.pass_rate * 100.0
    );
    let agreement = |p: &Progress| p.agreement;
    let now = last.agreement.map_or_else(
        || "none yet".to_owned(),
        |value| format!("{:.1}%", value * 100.0),
    );
    let _ = writeln!(text, "\n  agreement with the teacher, last 500: {now}");
    let agreement = columns(progress, agreement);
    let floor = floor(&agreement);
    let label = format!("{:.0}%", floor * 100.0);
    text += &chart(&agreement, [floor, 1.0], ["100%", &label]);

    let losses = columns(progress, |p| Some(p.eval_loss));
    let highest = losses.iter().flatten().copied().fold(0.0, f32::max);
    let _ = writeln!(text, "\n  eval loss: {:.4}", last.eval_loss);
    text += &chart(&losses, [0.0, highest], [&format!("{highest:.2}"), "0"]);
    let _ = writeln!(text, "{:>8} 0{:>2$}", "", last.samples, WIDTH - 1);

    let events: Vec<_> = (progress.iter())
        .filter_map(|p| Some((p.samples, p.event.as_ref()?)))
        .collect();
    if !events.is_empty() {
        text.push('\n');
    }
    for (samples, event) in &events[events.len().saturating_sub(SHOWN)..] {
        let _ = writeln!(text, "  after {samples}: {event}");
    }
    text
}

/// The latest value within each column; the horizontal axis is the number of live inputs.
fn columns(progress: &[Progress], value: impl Fn(&Progress) -> Option<f32>) -> Vec<Option<f32>> {
    let last = progress.last().map_or(0, |p| p.samples).max(1);
    let mut columns = vec![None; WIDTH];
    for progress in progress {
        let column = progress.samples as u128 * (WIDTH as u128 - 1) / u128::from(last);
        if let Some(value) = value(progress) {
            columns[column as usize] = Some(value);
        }
    }
    // Few points leave gaps, in which nothing changed.
    let mut latest = None;
    for column in &mut columns {
        latest = column.or(latest);
        *column = latest;
    }
    columns
}

/// Where the axis starts so that small changes are visible: the lowest tenth reached after the
/// start, which is always bad.
fn floor(columns: &[Option<f32>]) -> f32 {
    let settled = columns.iter().skip(WIDTH / 10).flatten();
    let lowest = settled.copied().fold(0.9, f32::min);
    (lowest * 10.0).floor() / 10.0
}

fn chart(columns: &[Option<f32>], [bottom, top]: [f32; 2], labels: [&str; 2]) -> String {
    const EIGHTHS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

    let mut text = String::new();
    for row in 0..HEIGHT {
        let label = match row {
            0 => labels[0],
            _ if row == HEIGHT - 1 => labels[1],
            _ => "",
        };
        let below = (HEIGHT - 1 - row) * 8;
        let line: String = (columns.iter())
            .map(|value| {
                let Some(value) = value.filter(|_| top > bottom) else {
                    return ' ';
                };
                // Below the axis turns into 0.
                let share = (value - bottom) / (top - bottom);
                let height = (share * (HEIGHT * 8) as f32).round() as usize;
                EIGHTHS[height.saturating_sub(below).min(8)]
            })
            .collect();
        let _ = writeln!(text, "{label:>8} {}", line.trim_end());
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_hold_the_latest_value_and_fill_gaps() {
        let progress =
            [(0, None), (50, Some(0.25)), (100, Some(1.0))].map(|(samples, agreement)| Progress {
                samples,
                agreement,
                ..Progress::default()
            });
        let columns = columns(&progress, |p| p.agreement);
        assert_eq!(columns[28], None);
        assert_eq!(columns[29], Some(0.25));
        assert_eq!(columns[WIDTH - 2], Some(0.25));
        assert_eq!(columns[WIDTH - 1], Some(1.0));
    }

    #[test]
    fn bars_are_as_high_as_their_values() {
        let drawn = chart(
            &[Some(1.0), Some(0.5), Some(0.0), None],
            [0.0, 1.0],
            ["1", "0"],
        );
        let bars: Vec<_> = drawn.lines().map(|line| line[8..].trim_start()).collect();
        assert_eq!(bars, ["█", "█", "█▄", "██", "██"]);
        // Nothing to divide by.
        assert!(!chart(&[Some(0.0)], [0.0; 2], ["0", "0"]).contains('█'));
    }

    #[test]
    fn the_axis_ignores_the_bad_start() {
        let mut columns = vec![Some(0.98); WIDTH];
        columns[0] = Some(0.1);
        assert_eq!(floor(&columns), 0.9);
        columns[WIDTH - 1] = Some(0.57);
        assert_eq!(floor(&columns), 0.5);
    }
}
