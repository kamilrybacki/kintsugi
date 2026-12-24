// docs:serve
use axum::{Json, Router, routing::post};
use triage::{Ticket, is_urgent};

/// Staging: answers right away and learns from every ticket.
#[cfg(feature = "tune")]
fn decide(ticket: Ticket) -> bool {
    is_urgent::unfreeze().call(ticket).value
}

/// Production: the frozen weights, and nothing else.
#[cfg(not(feature = "tune"))]
fn decide(ticket: Ticket) -> bool {
    is_urgent(ticket)
}

async fn triage(Json(ticket): Json<Ticket>) -> Json<bool> {
    Json(decide(ticket))
}

#[cfg(feature = "tune")]
async fn freeze() -> Result<&'static str, (axum::http::StatusCode, String)> {
    // Training takes a few milliseconds, too long for an async worker.
    let result = tokio::task::spawn_blocking(is_urgent::freeze).await;
    match result.expect("freezing doesn't panic") {
        Ok(()) => Ok("frozen"),
        Err(why) => Err((axum::http::StatusCode::CONFLICT, why.to_string())),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let app = Router::new().route("/triage", post(triage));

    #[cfg(feature = "tune")]
    let app = {
        compiler::install(teacher())?;
        app.route("/freeze", post(freeze))
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:3000").await?;
    Ok(axum::serve(listener, app).await?)
}
// docs:end

#[cfg(feature = "tune")]
fn teacher() -> compiler::adapters::MockTeacher {
    compiler::adapters::MockTeacher::new(7).with_rule("is_urgent", |ticket| {
        !ticket.flag("is_billing")
            && (ticket.number("error_rate") > 40.0
                || ticket.flag("mentions_outage")
                    && ticket.number("affected_users") > 2_500.0)
    })
}
