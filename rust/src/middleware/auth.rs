
use rocket::{
    http::Status,
    request::{FromRequest, Outcome, Request},
};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use std::env;

pub struct ApiKey;

fn verify_api_key(api_key: &str) -> bool {
    let stored_hash = env::var("API_KEY_HASH").unwrap_or_default();
    let salt = env::var("API_KEY_SALT").unwrap_or_default();

    if api_key.is_empty() || stored_hash.is_empty() || salt.is_empty() {
        eprintln!("Missing API key, stored hash, or salt.");
        return false;
    }

    let salted_key = format!("{}{}", api_key, salt);
    let calculated_hash = Sha256::digest(salted_key.as_bytes());

    let Ok(expected_hash) = hex::decode(stored_hash) else {
        return false;
    };

    if expected_hash.len() != calculated_hash.len() {
        return false;
    }

    calculated_hash.as_slice().ct_eq(&expected_hash).into()
}

#[rocket::async_trait]
impl<'r> FromRequest<'r> for ApiKey {
    type Error = ();

    async fn from_request(
        request: &'r Request<'_>,
    ) -> Outcome<Self, Self::Error> {
        let enabled = env::var("USE_API_KEY")
            .unwrap_or_else(|_| "false".to_string())
            .parse::<bool>()
            .unwrap_or(false);

        if !enabled {
            return Outcome::Success(ApiKey);
        }

        let Some(api_key) = request.headers().get_one("X-API-Key") else {
            return Outcome::Error((Status::Unauthorized, ()));
        };

        if !verify_api_key(api_key) {
            return Outcome::Error((Status::Unauthorized, ()));
        }

        Outcome::Success(ApiKey)
    }
}
