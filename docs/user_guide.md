# User Guide

## Running Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment variables:**
   Copy `.env.example` to `.env` and set `OPENAI_API_KEY` (never commit `.env`).
3. **Run the data pipeline (optional for Streamlit, which auto-initializes on first boot):**
   ```bash
   python main.py
   ```
4. **Start the Streamlit dashboard:**
   ```bash
   streamlit run frontend/app.py
   ```

## Using the Streamlit Dashboard

- **Sidebar Status:** View LLM readiness and active dataset row counts (`Customers`, `Products`, `Sales`) without triggering external API calls on startup.
- **Ask Questions:** Type any business question in the chat input or click an **Example Questions** button in the sidebar.
- **Inspect Details:** Expand **Generated SQL Query**, **SQL Query Results**, **Agent Outputs & Execution Details**, and **Errors & Warnings** beneath any response.
- **Download Outputs:** Use **Download Report (Markdown)**, **Download Report (JSON)**, or **Download Interactive Chart (HTML)** for shareable artifacts.

## Uploading Custom CSV Datasets

1. Open **Optional: Upload Custom CSV Datasets** in the sidebar.
2. Upload all three files with required columns:
   - `customers.csv`: `customer_id`, `customer_name`, `gender`, `city`, `signup_date`
   - `products.csv`: `product_id`, `product_name`, `category`, `unit_price`
   - `sales.csv`: `transaction_id`, `customer_id`, `product_id`, `quantity`, `transaction_date`, `region`, `payment_method`
3. Click **Load Uploaded Datasets into Session Workspace**. Uploaded data runs in an isolated temporary workspace without modifying the demo dataset. Use **Reset to Demo Dataset** to return to the built-in data.

## CLI Options (`main.py`)

Run individual agents or the LangGraph orchestrator from the command line:

```bash
python main.py --skip-pipeline --ask "What is our total revenue?"
python main.py --skip-pipeline --ask-sql "List the top 5 products by revenue."
python main.py --skip-pipeline --ask-viz "Show monthly revenue in a line chart."
python main.py --skip-pipeline --ask-insights "Analyze regional performance and risks."
python main.py --skip-pipeline --ask-orchestrator "Perform a complete business analysis with charts and recommendations."
```

## Deploying on Streamlit Community Cloud

1. Push the repository to GitHub (`.env` and `.streamlit/secrets.toml` are excluded by `.gitignore`).
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io) with main file path `frontend/app.py`.
3. Add `OPENAI_API_KEY`, `LLM_PROVIDER`, `LLM_MODEL`, and `LLM_TEMPERATURE` in **App Settings → Secrets**.
4. Deploy: the app initializes `database/business_intelligence.db` and `outputs/` directories automatically on first boot.
