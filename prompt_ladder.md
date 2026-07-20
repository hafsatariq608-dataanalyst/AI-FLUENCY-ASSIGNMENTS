### Baseline (Version 0)

**The Prompt:**
> Write backend code for an API.

**The Output:**
```python
from flask import Flask, jsonify, request

app = Flask(__name__)

@app.route('/api/data', methods=['GET'])
def get_data():
    return jsonify({"message": "Hello World", "status": "success"})

if __name__ == '__main__':
    app.run(debug=True)
    ```
 #### Notes
* **What changed:** Baseline lazy prompt.
* **What improved:** Generates simple API boilerplate.
* **What failed:** Lacks database tools, data models, or real processing logic.
* **What to try next:** Add a clear functional goal.
### Version 1: Clearer Goal

**The Prompt:**
> Write backend code for an API. The API needs to accept a JSON payload of user transactions, run a clustering model on them, and return the cluster assignments.

**The Output:**
```python
from flask import Flask, request, jsonify
import pandas as pd
from sklearn.cluster import KMeans

app = Flask(__name__)

@app.route('/cluster', methods=['POST'])
def cluster_transactions():
    data = request.json
    df = pd.DataFrame(data)
    
    # Assuming data is preprocessed and numeric
    kmeans = KMeans(n_clusters=3)
    df['cluster'] = kmeans.fit_predict(df)
    
    return jsonify(df.to_dict(orient='records'))
###Notes
**What changed:** Added a specific functional goal (accept transaction data, run clustering, return assignments).

**What improved:** The code switched from a generic boilerplate to a functional POST endpoint that initializes a clustering model.

**What failed:** It still guesses the wrong framework (Flask) and blindly assumes incoming data is perfectly clean and numeric, which would crash on messy text fields.

**What to try next:** Add real technical context like the framework requirement (FastAPI) and details on the machine learning model artifact.
###Version 2: Real Context

**The Prompt:**
> Write backend code for an API. The API needs to accept a JSON payload of user transactions, run a clustering model on them, and return the cluster assignments. Context: The system processes retail transaction histories (amount, category, timestamp) using a pre-trained scikit-learn pipeline saved locally as model.pkl. The backend must use FastAPI, not Flask.
**The Output:**
```python
from fastapi import FastAPI
import pandas as pd
import joblib
from pydantic import BaseModel
from typing import List

app = FastAPI()
model = joblib.load("model.pkl")

class Transaction(BaseModel):
    amount: float
    category: str
    timestamp: str

@app.post("/cluster")
def get_clusters(transactions: List[Transaction]):
    data = [t.dict() for t in transactions]
    df = pd.DataFrame(data)
    
    predictions = model.predict(df)
    
    return {"clusters": predictions.tolist()}
    ```

###Notes
**What changed:** Specified the framework (FastAPI), structural input data fields (amount, category, timestamp), and that the model is a pre-trained pipeline loaded via a local file.

**What improved:** The code now drops the training-on-the-fly logic, utilizes FastAPIs Pydantic validation for the schema fields, and correctly loads a saved model pipeline using joblib.

**What failed:** Loading a model directly at the global execution scope without error handling means the entire API server will crash on startup if the file is missing or corrupted.

**What to try next:** Add explicit verification requirements and error handling to manage model loading and validation failures safely.


### Version 3: Verification Requirements & Error Handling

**The Prompt:**
> Write backend code for an API. The API needs to accept a JSON payload of user transactions, run a clustering model on them, and return the cluster assignments. Context: The system processes retail transaction histories (amount, category, timestamp) using a pre-trained scikit-learn pipeline saved locally as `model.pkl`. The backend must use FastAPI, not Flask. Verification Requirements: Use FastAPI startup events or an explicit initialization block with robust try-except error handling to verify the model file loads successfully before accepting requests. Return a clear HTTP 500 error if inference fails.

**The Output:**
```python
from fastapi import FastAPI, HTTPException
import pandas as pd
import joblib
from pydantic import BaseModel
from typing import List
from contextlib import asynccontextmanager

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    try:
        model = joblib.load("model.pkl")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise RuntimeError("Model file missing or corrupted.")
    yield

app = FastAPI(lifespan=lifespan)

class Transaction(BaseModel):
    amount: float
    category: str
    timestamp: str

@app.post("/cluster")
def get_clusters(transactions: List[Transaction]):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not initialized.")
    try:
        df = pd.DataFrame([t.model_dump() for t in transactions])
        predictions = model.predict(df)
        return {"clusters": predictions.tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
        
###Notes
**What changed:** Demanded safe initialization checks and structured HTTP error responses for runtime exceptions.

**What improved:** Implements FastAPIs lifespan context manager to load the model securely and guards the inference step with explicit HTTPException returns instead of letting the application crash.

**What failed:** The code outputs inline terminal print() statements for logging and dumps unedited error details back to the client, which leaks backend structural details.

**What to try next:** Introduce strict constraints regarding production engineering standards (logging, typing, and security).
###Version 4: Constraints

***The Prompt:***

> Write backend code for an API. The API needs to accept a JSON payload of user transactions, run a clustering model on them, and return the cluster assignments. Context: The system processes retail transaction histories (amount, category, timestamp) using a pre-trained scikit-learn pipeline saved locally as model.pkl. The backend must use FastAPI, not Flask. Verification Requirements: Use FastAPI startup events or an explicit initialization block with robust try-except error handling to verify the model file loads successfully before accepting requests. Return a clear HTTP 500 error if inference fails. Constraints: Do not use native print statements; use the standard Python logging module. Do not expose internal raw exception messages to the client response. All functions must contain complete PEP 484 type hints.
**The Output:**
```python
import logging
from fastapi import FastAPI, HTTPException, status
import pandas as pd
import joblib
from pydantic import BaseModel
from typing import List, Dict, Any
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

model: Any = None

@asynccontextmanager
async def lifespan(app: FastAPI) -> Any:
    global model
    try:
        model = joblib.load("model.pkl")
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Critical initialization error: {e}")
        raise RuntimeError("Model initialization failed.")
    yield

app = FastAPI(lifespan=lifespan)

class Transaction(BaseModel):
    amount: float
    category: str
    timestamp: str

@app.post("/cluster", response_model=Dict[str, List[int]])
def get_clusters(transactions: List[Transaction]) -> Dict[str, List[int]]:
    if model is None:
        logger.error("Inference attempted while model was uninitialized.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail="Internal prediction service unavailable."
        )
    try:
        df: pd.DataFrame = pd.DataFrame([t.model_dump() for t in transactions])
        predictions: Any = model.predict(df)
        return {"clusters": predictions.tolist()}
    except Exception:
        logger.exception("Exception encountered during model prediction.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail="Error processing transaction data pipeline."
        )

### Notes
**What changed:** Prohibited print statements and raw error leakage; forced standard logging and comprehensive type hinting.

**What improved:** Matches industry-standard backend design. It safely abstracts client-facing error strings while keeping detailed trace logs on the server side via logger.exception. Type signatures are fully defined.

**What failed:** The script is standalone and lacks structured documentation for deployment, package requirements, or operational tracking.

**What to try next:** Add a specified output format layer to structure the response code, configuration instructions, and a deployment readiness checklist cleanly.


### Version 5: Specified Output Format

**The Prompt:**
> Write backend code for an API. The API needs to accept a JSON payload of user transactions, run a clustering model on them, and return the cluster assignments. Context: The system processes retail transaction histories (amount, category, timestamp) using a pre-trained scikit-learn pipeline saved locally as `model.pkl`. The backend must use FastAPI, not Flask. Verification Requirements: Use FastAPI startup events or an explicit initialization block with robust try-except error handling to verify the model file loads successfully before accepting requests. Return a clear HTTP 500 error if inference fails. Constraints: Do not use native print statements; use the standard Python `logging` module. Do not expose internal raw exception messages to the client response. All functions must contain complete PEP 484 type hints. Output Format: Present the solution in three clear Markdown sections: 1. Dependencies (`requirements.txt` format), 2. Code implementation (`main.py`), and 3. A checklist detailing how to locally verify the script works.

**The Output:**

#### 1. Dependencies
```text
fastapi==0.110.0
uvicorn==0.28.0
pandas==2.2.1
scikit-learn==1.4.1.post1
joblib==1.3.2

#### 2. Code Implementation (main.py)

import logging
from fastapi import FastAPI, HTTPException, status
import pandas as pd
import joblib
from pydantic import BaseModel
from typing import List, Dict, Any
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

model: Any = None

@asynccontextmanager
async def lifespan(app: FastAPI) -> Any:
    global model
    try:
        model = joblib.load("model.pkl")
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Critical initialization error: {e}")
        raise RuntimeError("Model initialization failed.")
    yield

app = FastAPI(lifespan=lifespan)

class Transaction(BaseModel):
    amount: float
    category: str
    timestamp: str

@app.post("/cluster", response_model=Dict[str, List[int]])
def get_clusters(transactions: List[Transaction]) -> Dict[str, List[int]]:
    if model is None:
        logger.error("Inference attempted while model was uninitialized.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail="Internal prediction service unavailable."
        )
    try:
        df: pd.DataFrame = pd.DataFrame([t.model_dump() for t in transactions])
        predictions: Any = model.predict(df)
        return {"clusters": predictions.tolist()}
    except Exception:
        logger.exception("Exception encountered during model prediction.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail="Error processing transaction data pipeline."
        )
        ``` 

 ####  3. Local Verification Checklist
[ ] Place your serialized pipeline file as model.pkl in the scripts root directory.

[ ] Initialize your virtual environment and install dependencies: pip install -r requirements.txt.

[ ] Spin up the live FastAPI local application instance: uvicorn main:app --reload.

[ ] Dispatch an HTTP POST payload array query to /cluster to confirm response output status.

###Notes
**What changed:** Specified a structured three-part markdown format separating environment requirements, the core application logic, and deployment validation tracking.

**What improved:** Output is modular and directly operational. It explicitly defines dependency alignment and immediate deployment checks.

**What failed:** Nothing failed at this final layer. The output matches all technical bounds cleanly.

**What to try next:** Consolidate into the final reusable prompt format.

####Final Reusable Prompt
Role: Production-Grade ML Backend Engineer

Task: Write a robust, production-ready FastAPI backend script designed to serve an inference endpoint for an offline machine learning pipeline.

Context:
- Framework: FastAPI
- Input Data: JSON array representing data rows with specific feature schemas.
- Model Component: A pre-trained scikit-learn model/pipeline loaded from a local serialized file (e.g., `model.pkl` via joblib).

Constraints:
1. Lifespan & Initialization: Load the model exactly once using FastAPI`s modern async lifespan context manager. Do not load models on global execution scope without protection.
2. Error Boundaries: Wrap initialization and inference blocks in comprehensive try-except guards. If the model file fails to load during startup, halt execution. If prediction fails at runtime, return a clean HTTP 500 error without exposing internal tracebacks or system paths to the client response.
3. Observability: Use Python`s standard `logging` library to track initialization progress and capture detailed execution exceptions locally. Do not use plain `print()` commands.
4. Type Integrity: Enforce strict PEP 484 type hints across all function parameters, operational models, and function return values. Ensure Pydantic is utilized to validate payload parameters explicitly.

Output Structure Required:
Your output must be divided into three explicit Markdown headers:
### 1. Dependencies
A clean list formatted as a standard `requirements.txt` file detailing necessary versions.

### 2. Code Implementation
A single, complete code block named `main.py` implementing the logic described above.

### 3. Local Verification Checklist
A step-by-step markdown task list explaining how an engineer can verify this server functions properly from an isolated environment terminal.