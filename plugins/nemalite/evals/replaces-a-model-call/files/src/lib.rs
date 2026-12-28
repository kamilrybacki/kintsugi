//! Decides which hosts an operator looks at.

pub struct Host {
    pub name: String,
    /// In percent.
    pub cpu: f32,
    /// Rarely above 500.
    pub errors_per_minute: f32,
    pub in_maintenance: bool,
}

/// Sends a prompt to the model gateway and returns its answer.
pub trait Model {
    fn ask(&self, prompt: &str) -> String;
}

/// Called for about 4,000 hosts every ten seconds.
pub fn needs_attention(host: &Host, model: &dyn Model) -> bool {
    let prompt = format!(
        "You are an experienced operator who watches a fleet of web servers. \
         CPU: {}%, errors per minute: {}, in maintenance: {}. \
         Judge both numbers together: errors matter more on a busy host. \
         Would you want to be paged for this host? Answer yes or no.",
        host.cpu, host.errors_per_minute, host.in_maintenance
    );
    model.ask(&prompt).trim().eq_ignore_ascii_case("yes")
}
