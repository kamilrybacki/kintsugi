//! Builds a separate application the way production would and checks what it gets.
//!
//! This has to happen in another Cargo workspace: only there it is certain that no other crate
//! switches `online-tuning` on.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use nemalite::domain::{Activation, Shape, schema_fingerprint};
use nemalite::{Feature, FeatureEncode, SpecHash, WeightArtifact};

const BEHAVIOR: &str = "Is the load above one?";

const MAIN: &str = r#"
use nemalite::{EvalCase, Feature, FeatureEncode, nematic_fn};

pub struct Load(f32);

impl FeatureEncode for Load {
    const FEATURES: &'static [Feature] = &[Feature::real("load")];
    fn write(&self, out: &mut [f32]) { out[0] = self.0; }
}

fn suite() -> Vec<EvalCase<Load, bool>> { vec![EvalCase::new(Load(2.0), true)] }

#[nematic_fn(
    behavior = "Is the load above one?",
    eval_suite = [suite],
    hidden = 1
)]
fn is_high(load: Load) -> bool;

fn main() {
    println!("{} {}", is_high(Load(2.0)), is_high(Load(0.5)));
}
"#;

struct App {
    root: PathBuf,
}

impl App {
    fn create() -> Self {
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("frozen_build");
        let _ = fs::remove_dir_all(root.join("app"));
        let app = Self { root };
        let lib = env!("CARGO_MANIFEST_DIR");
        app.write(
            "Cargo.toml",
            format!(
                "[package]\nname = \"app\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\
                 [dependencies]\nnemalite = {{ path = {lib:?} }}\n[workspace]\n"
            ),
        );
        app.write("src/main.rs", MAIN);
        // The same dependency versions as here, all of which are already downloaded.
        let _ = fs::copy(Path::new(lib).join("../Cargo.lock"), app.path("Cargo.lock"));
        app
    }

    fn path(&self, relative: &str) -> PathBuf {
        self.root.join("app").join(relative)
    }

    fn write(&self, relative: &str, contents: impl AsRef<[u8]>) {
        let path = self.path(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
    }

    fn cargo(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO"))
            .args(args)
            .arg("--offline")
            .current_dir(self.root.join("app"))
            .env("CARGO_TARGET_DIR", self.root.join("target"))
            .output()
            .unwrap()
    }

    fn build_error(&self) -> String {
        let output = self.cargo(&["build", "--release"]);
        assert!(!output.status.success(), "the build should have failed");
        String::from_utf8(output.stderr).unwrap()
    }

    fn output_of(&self, args: &[&str]) -> String {
        let output = self.cargo(args);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{errors}");
        String::from_utf8(output.stdout).unwrap()
    }
}

/// `sigmoid(10 * relu(load) - 10)`
fn weights(spec: SpecHash) -> WeightArtifact {
    const INPUTS: &[Feature] = &[Feature::real("load")];
    WeightArtifact {
        spec,
        schema: schema_fingerprint(INPUTS, bool::FEATURES),
        shape: Shape::new(1, 1, 1),
        activation: Activation::Sigmoid,
        params: vec![1.0, 0.0, 10.0, -10.0],
    }
}

#[test]
fn production_builds_are_checked_and_free_of_tuning_code() {
    let app = App::create();

    // Without weights there is no build, and the error says what to do about it.
    let error = app.build_error();
    assert!(error.contains("`is_high` has no frozen weights"), "{error}");
    let (_, rest) = error.split_once(".nemalite/artifacts/").unwrap();
    let (hash, _) = rest.split_once(".bin").unwrap();
    let spec = SpecHash::from_raw(u64::from_str_radix(hash, 16).unwrap());
    let artifact = format!(".nemalite/artifacts/{hash}.bin");

    // With weights it works. Touching the source stands in for the build script of a real crate.
    app.write(&artifact, weights(spec).to_bytes());
    app.write("src/main.rs", format!("{MAIN}\n"));
    assert_eq!(app.output_of(&["run", "--release"]), "true false\n");

    // Neither the tuning dependencies nor the spec text make it into the application.
    let dependencies = app.output_of(&["tree", "--edges", "normal"]);
    assert!(dependencies.contains("nemalite"));
    assert!(!dependencies.contains("arc-swap"), "{dependencies}");
    let binary = format!("target/release/app{}", std::env::consts::EXE_SUFFIX);
    let binary = fs::read(app.root.join(binary)).unwrap();
    let contains = |text: &str| binary.windows(text.len()).any(|w| w == text.as_bytes());
    assert!(!contains(BEHAVIOR));

    // Shadow mode does not exist.
    for call in ["is_high::unfreeze();", "let _ = is_high::freeze();"] {
        app.write(
            "src/main.rs",
            MAIN.replace("fn main() {", &format!("fn main() {{ {call}")),
        );
        let error = app.build_error();
        assert!(error.contains("is_high"), "{error}");
    }
    app.write("src/main.rs", MAIN);

    // Neither does feedback, unless the application asks for it. Then it still can't train, and still
    // doesn't tell anybody what the function is for.
    let deciding = MAIN.replace(
        "fn main() {",
        "fn main() {
            use nemalite::feedback::{FileLog, install};
            install(FileLog::in_folder(\"decisions\")).unwrap();
            is_high::decide(Load(0.5)).wrong();
            let later = is_high::explore(Load(2.0), 0.0).keep();
            is_high::recall(&later).unwrap().cost(|yes| if yes { 1.0 } else { 9.0 });
        ",
    );
    app.write("src/main.rs", &deciding);
    let error = app.build_error();
    assert!(error.contains("is_high"), "{error}");
    let manifest = fs::read_to_string(app.path("Cargo.toml")).unwrap();
    let feature = manifest.replace(" }\n", ", features = [\"feedback\"] }\n");
    app.write("Cargo.toml", feature);
    assert_eq!(app.output_of(&["run", "--release"]), "true false\n");
    let log = fs::read_to_string(app.path(&format!("decisions/is_high-{hash}.csv"))).unwrap();
    assert!(
        log.ends_with("chance\n0.5,0,1,,,,1\n2,1,,9,1,,1\n"),
        "{log}"
    );
    let dependencies = app.output_of(&["tree", "--edges", "normal"]);
    assert!(!dependencies.contains("arc-swap"), "{dependencies}");
    let binary = format!("target/release/app{}", std::env::consts::EXE_SUFFIX);
    let binary = fs::read(app.root.join(binary)).unwrap();
    assert!(!(binary.windows(BEHAVIOR.len())).any(|w| w == BEHAVIOR.as_bytes()));
    app.write("Cargo.toml", manifest);
    app.write("src/main.rs", MAIN);

    // Damaged weights, weights of another spec and weights for other features do not compile.
    let mut damaged = weights(spec).to_bytes();
    *damaged.last_mut().unwrap() ^= 1;
    app.write(&artifact, damaged);
    let error = app.build_error();
    assert!(error.contains("checksum mismatch"), "{error}");

    app.write(&artifact, weights(SpecHash::from_raw(1)).to_bytes());
    let error = app.build_error();
    assert!(error.contains("belong to a different spec"), "{error}");

    app.write(&artifact, weights(spec).to_bytes());
    app.write(
        "src/main.rs",
        MAIN.replace(r#"real("load")"#, r#"real("speed")"#),
    );
    let error = app.build_error();
    assert!(error.contains("features have changed"), "{error}");
}
