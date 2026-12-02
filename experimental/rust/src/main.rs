mod middleware;

use middleware::auth::ApiKey;

use rocket::serde::{json::Json, Serialize};
use rocket::{get, launch, routes};

use utoipa::{
    openapi::security::{ApiKey as OpenApiApiKey, ApiKeyValue, SecurityScheme},
    Modify, OpenApi,
};

use utoipa_swagger_ui::SwaggerUi;

#[derive(Serialize, utoipa::ToSchema)]
#[serde(crate = "rocket::serde")]
struct MainResponse {
    result: String,
}

struct ApiKeySecurity;

impl Modify for ApiKeySecurity {
    fn modify(&self, openapi: &mut utoipa::openapi::OpenApi) {
        let components = openapi.components.get_or_insert_with(Default::default);

        components.add_security_scheme(
            "ApiKey",
            SecurityScheme::ApiKey(OpenApiApiKey::Header(ApiKeyValue::new("X-API-Key"))),
        );
    }
}

#[utoipa::path(
    get,
    path = "/",
    responses(
        (status = 200, description = "Success", body = MainResponse)
    ),
    security(
        ("ApiKey" = [])
    )
)]
#[get("/")]
fn main_response(_auth: ApiKey) -> Json<MainResponse> {
    Json(MainResponse {
        result: "Hello World".to_string(),
    })
}

#[derive(OpenApi)]
#[openapi(
    paths(main_response),
    components(schemas(MainResponse)),
    modifiers(&ApiKeySecurity)
)]
struct ApiDoc;

#[launch]
fn rocket() -> _ {
    dotenvy::dotenv().ok();

    rocket::build().mount("/", routes![main_response]).mount(
        "/",
        SwaggerUi::new("/docs/<_..>").url("/api-docs/openapi.json", ApiDoc::openapi()),
    )
}
