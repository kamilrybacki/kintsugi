//! Worms on a plate of salt, see `examples/worm`. Visitors move the salt and put things in the way.

use std::cell::RefCell;

use worm::dish::{Chance, Dish, RADIUS, Worm};
use worm::{turn_when_fed, turn_when_starved};

/// Numbers per worm: where it is, what it senses, and what it makes of that.
const REPORT: usize = 6;

struct Plate {
    dish: Dish,
    worms: Vec<Worm>,
    chance: Chance,
    report: Vec<f32>,
    crumbs: Vec<f32>,
}

thread_local! {
    static PLATE: RefCell<Option<Plate>> = const { RefCell::new(None) };
}

/// Runs something on the plate, if there is one.
fn with<T>(run: impl FnOnce(&mut Plate) -> T) -> Option<T> {
    PLATE.with_borrow_mut(|plate| plate.as_mut().map(run))
}

impl Plate {
    fn new(seed: u32, worms: usize) -> Self {
        let mut chance = Chance(seed.into());
        let dish = Dish::random(&mut chance);
        let worms = (0..worms)
            .map(|_| Worm::new(&dish, &mut chance))
            .collect::<Vec<_>>();
        let mut plate = Self {
            report: vec![0.0; REPORT * worms.len()],
            crumbs: Vec::new(),
            dish,
            worms,
            chance,
        };
        plate.list_crumbs();
        plate
    }

    fn list_crumbs(&mut self) {
        self.crumbs = (self.dish.crumbs.iter())
            .flat_map(|&([x, y], size)| [x, y, size])
            .collect();
    }

    /// Five seconds of every worm's life.
    fn crawl(&mut self, starved: bool) {
        let decide = if starved {
            turn_when_starved
        } else {
            turn_when_fed
        };
        let reports = self.report.as_chunks_mut::<REPORT>().0;
        for (worm, report) in self.worms.iter_mut().zip(reports) {
            let sensed = worm.sensed;
            let turn = decide(sensed);
            worm.crawl(&self.dish, turn, &mut self.chance);
            let [x, y] = worm.place;
            let flags = [sensed.touched, turn].map(f32::from);
            *report = [x, y, sensed.salt, sensed.change, flags[0], flags[1]];
        }
    }

    /// Puts something in the way, or takes away what is there.
    fn touch(&mut self, x: f32, y: f32, size: f32) {
        let far = |[a, b]: [f32; 2]| (a - x).hypot(b - y);
        let before = self.dish.crumbs.len();
        self.dish.crumbs.retain(|&(place, size)| far(place) > size);
        if self.dish.crumbs.len() == before {
            self.dish.crumbs.push(([x, y], size));
            // Nobody gets squashed.
            for worm in &mut self.worms {
                let gap = far(worm.place);
                if gap <= size {
                    let (dx, dy) = match gap > 0.0 {
                        true => ((worm.place[0] - x) / gap, (worm.place[1] - y) / gap),
                        false => (1.0, 0.0),
                    };
                    worm.place = [x + 1.05 * size * dx, y + 1.05 * size * dy];
                }
            }
        }
        self.list_crumbs();
    }
}

/// Puts worms on a new plate.
#[unsafe(no_mangle)]
pub extern "C" fn dish_start(seed: u32, worms: usize) {
    PLATE.set(Some(Plate::new(seed, worms)));
}

#[unsafe(no_mangle)]
pub extern "C" fn dish_radius() -> f32 {
    RADIUS
}

#[unsafe(no_mangle)]
pub extern "C" fn dish_put_salt(x: f32, y: f32) {
    with(|plate| plate.dish.salt = [x, y]);
}

#[unsafe(no_mangle)]
pub extern "C" fn dish_salt_x() -> f32 {
    with(|plate| plate.dish.salt[0]).unwrap_or_default()
}

#[unsafe(no_mangle)]
pub extern "C" fn dish_salt_y() -> f32 {
    with(|plate| plate.dish.salt[1]).unwrap_or_default()
}

#[unsafe(no_mangle)]
pub extern "C" fn dish_salt_at(x: f32, y: f32) -> f32 {
    with(|plate| plate.dish.salt_at([x, y])).unwrap_or_default()
}

#[unsafe(no_mangle)]
pub extern "C" fn dish_touch(x: f32, y: f32, size: f32) {
    with(|plate| plate.touch(x, y, size));
}

/// Three numbers per crumb: where it is and how large.
#[unsafe(no_mangle)]
pub extern "C" fn dish_crumbs() -> *const f32 {
    with(|plate| plate.crumbs.as_ptr()).unwrap_or(std::ptr::null())
}

#[unsafe(no_mangle)]
pub extern "C" fn dish_crumbs_len() -> usize {
    with(|plate| plate.crumbs.len()).unwrap_or_default()
}

/// Lets all worms crawl for five seconds. Six numbers per worm: where it is now, then the salt, the
/// change and the touch that it sensed before, and whether it turned around.
#[unsafe(no_mangle)]
pub extern "C" fn dish_crawl(starved: bool) -> *const f32 {
    with(|plate| {
        plate.crawl(starved);
        plate.report.as_ptr()
    })
    .unwrap_or(std::ptr::null())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mean salt at the worms after an hour.
    fn salt(starved: bool) -> f32 {
        let mut plate = Plate::new(7, 40);
        (0..720).for_each(|_| plate.crawl(starved));
        plate.worms.iter().map(|worm| worm.sensed.salt).sum::<f32>() / 40.0
    }

    #[test]
    fn experience_decides_where_worms_go() {
        assert!(salt(false) > 80.0, "{}", salt(false));
        assert!(salt(true) < 10.0, "{}", salt(true));
    }

    #[test]
    fn worms_follow_the_salt() {
        let mut plate = Plate::new(7, 40);
        plate.dish.crumbs.clear();
        for salt in [[25.0, 0.0], [-25.0, 0.0]] {
            plate.dish.salt = salt;
            (0..720).for_each(|_| plate.crawl(false));
            let near = |worm: &&Worm| (worm.place[0] - salt[0]).hypot(worm.place[1]) < 12.0;
            let count = plate.worms.iter().filter(near).count();
            assert!(count > 35, "{count} of 40 found it");
        }
    }

    #[test]
    fn a_touch_puts_a_crumb_down_and_picks_it_up() {
        let mut plate = Plate::new(7, 40);
        let crumbs = plate.dish.crumbs.len();
        let [x, y] = plate.worms[0].place;
        plate.touch(x, y, 3.0);
        assert_eq!(plate.dish.crumbs.len(), crumbs + 1);
        let gap = (plate.worms[0].place[0] - x).hypot(plate.worms[0].place[1] - y);
        assert!(gap > 3.0);
        plate.touch(x, y, 3.0);
        assert_eq!(plate.dish.crumbs.len(), crumbs);
    }
}
