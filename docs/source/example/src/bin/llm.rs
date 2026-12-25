fn main() -> Result<(), Box<dyn std::error::Error>> {
    let secret = "placeholder";
    // docs:llm
    use compiler::adapters::{
        ApiKey, OpenAiConfig, OpenAiTeacher, ReplyFormat,
    };

    let mut config =
        OpenAiConfig::new("http://localhost:11434/v1", "qwen3:8b");
    config.batch_size = 10; // smaller batches suit smaller models
    config.reply_format = ReplyFormat::JsonObject; // if the server rejects JSON schemas
    config.extra_body.insert("temperature".into(), 0.into());
    config.api_key = Some(ApiKey::new(secret)); // only if the server wants one

    compiler::install(OpenAiTeacher::new(config))?;
    // docs:end
    // docs:shadow
    use kintsugi::tuning::{Dispatch, FreezeError};
    use triage::is_urgent;

    let ticket = triage::outages()[0].input;
    let answer = is_urgent::unfreeze().call(ticket);
    if answer.dispatch == Dispatch::QueueFull {
        println!(
            "teacher is falling behind, {} dropped",
            answer.stats.dropped
        );
    }
    if let Some(error) = is_urgent::unfreeze().last_error() {
        eprintln!("last failed step: {error}");
    }

    match is_urgent::freeze() {
        Ok(()) => println!("frozen"),
        Err(error @ FreezeError::NotReady { .. }) => println!("{error}"),
        Err(other) => return Err(other.into()),
    }
    // docs:end

    Ok(())
}

#[allow(dead_code)]
fn recording(
    teacher: compiler::adapters::MockTeacher,
) -> Result<(), Box<dyn std::error::Error>> {
    // docs:record
    use compiler::services::OnlineTuningConfig;

    compiler::install_with(
        teacher,
        OnlineTuningConfig {
            record_labels: true,
            ..OnlineTuningConfig::default()
        },
    )?;
    // docs:end
    Ok(())
}

#[allow(dead_code)]
fn on_its_own(
    teacher: compiler::adapters::MockTeacher,
) -> Result<(), Box<dyn std::error::Error>> {
    // docs:auto
    use compiler::services::OnlineTuningConfig;

    compiler::install_with(
        teacher,
        OnlineTuningConfig {
            freeze_every: Some(1_000),
            record_progress: true,
            ..OnlineTuningConfig::default()
        },
    )?;
    // docs:end
    Ok(())
}
