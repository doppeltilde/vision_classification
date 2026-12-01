
use reqwest::Client;
use serde_json::{json, Value};

const API_URL: &str = "http://localhost:8000/api/classify";

async fn fetch_network_image() -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let image_url = "https://www.akc.org/wp-content/uploads/2017/11/Greyhound-running.jpg";

    let response = reqwest::get(image_url).await?;
    let bytes = response.bytes().await?;

    Ok(bytes.to_vec())
}

fn beautify(json_string: &str) {
    match serde_json::from_str::<Value>(json_string) {
        Ok(value) => {
            println!("\n\n{}\n\n", 
                serde_json::to_string_pretty(&value).unwrap());
        }
        Err(e) => {
            println!("Error parsing JSON: {}", e);
            println!("\n\n{}\n\n", json_string);
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::new();

    let image = fetch_network_image().await?;

    let params = [
        ("label", "high"),
        ("score_threshold", "0.1"),
        ("every_n_frame", "3"),
    ];

    let form = reqwest::multipart::Form::new()
        .part(
            "file",
            reqwest::multipart::Part::bytes(image)
                .file_name("example"),
        );

    let response = client
        .post(API_URL)
        .query(&params)
        .header("Accept", "application/json")
        .header("X-API-Key", "example")
        .multipart(form)
        .send()
        .await?;

    if response.status().is_success() {
        println!("==============================================");

        let body = response.text().await?;
        beautify(&body);

        println!("==============================================");
    } else {
        eprintln!(
            "HTTP Error: {} - {}",
            response.status(),
            response.text().await?
        );
    }

    Ok(())
}
