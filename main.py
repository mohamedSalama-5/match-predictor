from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
from pydantic import BaseModel
app = FastAPI(title = "Match Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ARTIFACT = joblib.load("best_model.pkl")
MODEL = ARTIFACT["model"]
MODEL_COLUMNS = ARTIFACT["columns"]
AVAILABLE_TEAMS = ARTIFACT["teams"]


class MatchRequest(BaseModel):
    home_team: str
    away_team: str

def get_model_prediction(home_team: str, away_team: str):
    # تجهيز المدخلات بنفس أسماء الأعمدة اللي اتدرب عليها الموديل
    input_df = pd.DataFrame([{"HomeTeam": home_team, "AwayTeam": away_team}])
    input_encoded = pd.get_dummies(input_df).reindex(
        columns=MODEL_COLUMNS, fill_value=0
    )

    # حساب الاحتمالات من الموديل الحقيقي
    probs = MODEL.predict_proba(input_encoded)[0].tolist()
    probs = [round(p, 2) for p in probs]

    outcomes = ["Home Win", "Draw", "Away Win"]
    best_index = probs.index(max(probs))

    return outcomes[best_index], probs

@app.get("/teams")
def get_teams():
    return {"teams": AVAILABLE_TEAMS}

@app.post("/predict")
def predict_match(request: MatchRequest):
    if request.home_team == request.away_team:
        raise HTTPException(status_code=400, detail="Home and away teams must be different")
    if request.home_team not in AVAILABLE_TEAMS or request.away_team not in AVAILABLE_TEAMS:
        raise HTTPException(status_code=404, detail="Team not found")

    outcome, probs = get_model_prediction(request.home_team, request.away_team)
    return {
        "home_team": request.home_team,
        "away_team": request.away_team,
        "prediction": outcome,
        "probabilities" : {
            "home_win": probs[0],
            "draw": probs[1],
            "away_win": probs[2]
        }
    }

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)