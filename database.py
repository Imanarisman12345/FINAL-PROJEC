import sqlite3
from datetime import datetime

def init_db():
    conn = sqlite3.connect('predictions.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions 
                 (id INTEGER PRIMARY KEY,
                  disease TEXT,
                  confidence REAL,
                  timestamp TEXT)''')
    conn.commit()
    conn.close()

def save_prediction(pred_class, confidence):
    conn = sqlite3.connect('predictions.db')
    c = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        confidence_float = float(confidence)  
    except ValueError:
        confidence_float = 0.0  
    c.execute("INSERT INTO predictions (disease, confidence, timestamp) VALUES (?, ?, ?)", 
              (pred_class, confidence_float, timestamp))
    conn.commit()
    conn.close()

def get_history():
    conn = sqlite3.connect('predictions.db')
    c = conn.cursor()
    c.execute("SELECT disease, confidence, timestamp FROM predictions ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    return rows

init_db()