# SmartPark

SmartPark is a Flask prototype for managing a 20-bay parking facility. It supports vehicle check-in, vacant-bay assignment, registration lookup, and checkout based on actual elapsed time. Random Forest models score available bays and estimate occupancy and stay duration.

## Run locally

From the project directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 main.py
```

Open `http://127.0.0.1:5000` in a browser.

## Training data

The application generates synthetic parking examples at startup and uses them to train and evaluate its models. A separate dataset download is unnecessary.
