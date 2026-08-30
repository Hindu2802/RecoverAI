import os
import pandas as pd
import plotly.express as px
from dash import Dash, html, dcc, Input, Output
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

DATA_FILE = "recoverai_cleaned_data.csv"

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"{DATA_FILE} was not found. Put the CSV in the same folder as app.py."
    )

df = pd.read_csv(DATA_FILE)

# Same feature definition as the RecoverAI notebook
numeric_features = ["amount", "previous_success_rate", "retry_count"]
categorical_features = ["payment_method", "failure_reason"]
features = numeric_features + categorical_features

X = df[features]
y = df["recovered"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ],
    remainder="drop",
)

# Same best model selected in the notebook: Random Forest
model = Pipeline(
    [
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )),
    ]
)

model.fit(X, y)

# KPIs
total_payments = len(df)
revenue_at_risk = df["amount"].sum()
recovered_revenue = df.loc[df["recovered"] == 1, "amount"].sum()
recovery_rate = df["recovered"].mean() * 100

# Charts
method = (
    df.groupby("payment_method")["recovered"]
    .mean()
    .reset_index()
)
method["recovery_rate"] = method["recovered"] * 100

fig_method = px.bar(
    method,
    x="payment_method",
    y="recovery_rate",
    title="Recovery Rate by Payment Method",
    labels={"recovery_rate": "Recovery Rate (%)"},
)

failure = (
    df.groupby("failure_reason")["recovered"]
    .mean()
    .reset_index()
)
failure["recovery_rate"] = failure["recovered"] * 100

fig_failure = px.bar(
    failure,
    x="failure_reason",
    y="recovery_rate",
    title="Recovery Rate by Failure Reason",
    labels={"recovery_rate": "Recovery Rate (%)"},
)

app = Dash(__name__)
server = app.server

app.layout = html.Div(
    style={
        "fontFamily": "Arial",
        "maxWidth": "1100px",
        "margin": "auto",
        "padding": "30px",
    },
    children=[
        html.H1("💰 RecoverAI", style={"textAlign": "center"}),
        html.H3(
            "AI-Powered Revenue Recovery Platform",
            style={"textAlign": "center"},
        ),
        html.Hr(),

        html.Div(
            [
                html.Div([html.H4("Total Payments"), html.H2(f"{total_payments:,}")]),
                html.Div([html.H4("Revenue at Risk"), html.H2(f"₹{revenue_at_risk:,.0f}")]),
                html.Div([html.H4("Recovered Revenue"), html.H2(f"₹{recovered_revenue:,.0f}")]),
                html.Div([html.H4("Recovery Rate"), html.H2(f"{recovery_rate:.2f}%")]),
            ],
            style={
                "display": "grid",
                "gridTemplateColumns": "repeat(4, 1fr)",
                "gap": "20px",
                "textAlign": "center",
            },
        ),

        html.Hr(),
        html.H2("📊 Payment Analytics"),
        dcc.Graph(figure=fig_method),
        dcc.Graph(figure=fig_failure),

        html.Hr(),
        html.H2("🔮 AI Recovery Prediction"),
        html.P("Enter failed payment details:"),

        html.Label("Payment Amount (₹)"),
        dcc.Input(
            id="amount",
            type="number",
            value=2500,
            min=1,
            style={"width": "100%", "padding": "10px"},
        ),

        html.Br(), html.Br(),
        html.Label("Payment Method"),
        dcc.Dropdown(
            id="payment_method",
            options=[{"label": x, "value": x} for x in sorted(df["payment_method"].unique())],
            value=df["payment_method"].iloc[0],
        ),

        html.Br(),
        html.Label("Failure Reason"),
        dcc.Dropdown(
            id="failure_reason",
            options=[{"label": x, "value": x} for x in sorted(df["failure_reason"].unique())],
            value=df["failure_reason"].iloc[0],
        ),

        html.Br(),
        html.Label("Previous Success Rate"),
        dcc.Slider(
            id="success_rate",
            min=0,
            max=1,
            step=0.01,
            value=0.80,
            marks={0: "0%", 0.5: "50%", 1: "100%"},
        ),

        html.Br(),
        html.Label("Retry Count"),
        dcc.Input(
            id="retry_count",
            type="number",
            value=0,
            min=0,
            max=10,
            style={"width": "100%", "padding": "10px"},
        ),

        html.Br(), html.Br(),
        html.Button(
            "🚀 Predict Recovery",
            id="predict_button",
            n_clicks=0,
            style={"padding": "12px 25px", "fontSize": "16px"},
        ),

        html.Br(), html.Br(),
        html.Div(id="prediction_result", style={"fontSize": "20px", "padding": "20px"}),
    ],
)

@app.callback(
    Output("prediction_result", "children"),
    Input("predict_button", "n_clicks"),
    Input("amount", "value"),
    Input("payment_method", "value"),
    Input("failure_reason", "value"),
    Input("success_rate", "value"),
    Input("retry_count", "value"),
)
def predict(n_clicks, amount, payment_method, failure_reason, success_rate, retry_count):
    if n_clicks == 0:
        return html.P("Enter payment details and click Predict Recovery.")

    new_payment = pd.DataFrame(
        {
            "amount": [amount],
            "payment_method": [payment_method],
            "failure_reason": [failure_reason],
            "previous_success_rate": [success_rate],
            "retry_count": [retry_count],
        }
    )

    probability = model.predict_proba(new_payment)[0][1]
    expected_recovery = amount * probability

    if retry_count >= 3:
        action = "🛑 STOP RETRY"
        reason = "Too many retries have already been attempted."
    elif probability >= 0.80:
        action = "🔄 RETRY PAYMENT"
        reason = "High recovery probability."
    elif probability >= 0.50:
        action = "🔔 SEND PAYMENT REMINDER"
        reason = "Moderate recovery probability."
    else:
        action = "🔀 SUGGEST ALTERNATIVE PAYMENT"
        reason = "Low recovery probability."

    return html.Div(
        [
            html.H3("🎯 Recovery Probability"),
            html.H1(f"{probability * 100:.2f}%"),
            html.H3("💵 Expected Recovery"),
            html.H2(f"₹{expected_recovery:,.2f}"),
            html.H3("🤖 AI Recovery Agent"),
            html.H2(action),
            html.P(f"Reason: {reason}"),
        ]
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8052))
    app.run(host="0.0.0.0", port=port, debug=False)
