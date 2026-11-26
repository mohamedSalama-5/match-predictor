from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
app = FastAPI(title = "Match Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

AVAILABLE_TEAMS = [
    "Arsenal",
    "Chelsea",
    "Liverpool",
    "Manchester City",
    "Manchester United"
]

class MatchRequest(BaseModel):
    home_team: str
    away_team: str

def get_model_prediction(home_team: str, away_team: str):
    probs = [.62, 0.23, 0.15]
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