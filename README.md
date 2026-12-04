# Climate Monitoring and Big Data Analytics

## 1. Project Introduction

Climate Monitoring and Big Data Analytics collects genuine climate data,
provides interactive climate analytics and rainfall estimation, and presents
results in a six-section Streamlit dashboard. Local runs can also store data in
Hadoop HDFS and process it with Apache Spark.

The project does not use Arduino, sensors, Raspberry Pi, or any physical
weather station. All observations are obtained from public APIs or generated
only when explicitly enabled for development.

## 2. Problem Statement

Climate datasets are large, distributed, and irregular. The system demonstrates
how Python, HDFS, Spark, Spark SQL, and machine learning can be combined to
clean observations, calculate climate summaries, detect anomalies, and estimate
rainfall.

## 3. Objectives

- Collect historical climate records.
- Store raw and processed datasets in Hadoop HDFS.
- Process data with PySpark and Spark SQL.
- Analyze temperature, rainfall, humidity, wind, and cities.
- Detect statistical temperature and rainfall anomalies.
- Compare rainfall estimators against a previous-day baseline using
  chronological validation.
- Present live status and analytics in Streamlit.

## 4. Research Paper Connection

The project applies themes from "Recently Emerging Trends in Big Data Analytic
Methods for Modeling and Combating Climate Change Effects" (2024). It reflects
the paper's distributed storage, large-data processing, analytics, and
machine-learning concepts.

Correlation results are association measures only and do not establish
causation.

## 5. System Architecture

```text
NASA POWER / uploaded CSV / labeled development sample
                     |
                     v
                Ingestion
                     |
                     v
              Hadoop HDFS
                     |
                     v
               Apache Spark
                     |
                     v
          Cleaning and Spark SQL
                     |
                     v
             Climate analytics
                     |
                     v
       Rainfall estimator
                     |
                     v
             Streamlit dashboard
```

## 6. Technology Stack

- Python 3.12
- Apache Hadoop HDFS 3.3.6
- Apache Spark 3.5.5 / PySpark
- Spark SQL
- Scikit-learn
- Random Forest, Extra Trees, and Gradient Boosting regressors
- Pandas, NumPy, and Joblib
- Streamlit
- Plotly
- Docker and Docker Compose
- VS Code

## 7. Project Modules

| Module | Purpose |
|---|---|
| `ingestion/` | NASA POWER collection, synthetic development mode, validation |
| `storage/hdfs_manager.py` | WebHDFS status, directories, upload, retrieval, listing |
| `processing/` | Spark sessions, cleaning, SQL aggregations |
| `prediction/` | Feature engineering, training, metrics, prediction |
| `dashboard/app.py`, `dashboard/views/` | Six-page Streamlit interface |
| `visualization/` | Reusable Plotly charts |
| `docker/` | Hadoop NameNode/DataNode and Spark Compose configuration |

Dashboard pages are registered once through Streamlit's `st.navigation`.
Renderer modules live in `dashboard/views/`, outside Streamlit's auto-discovered
`pages/` directory. Climate pages share the sidebar date/city filters;
Dataset Management and Big Data Processing retain access to the full dataset.

## 8. Dataset Sources

- NASA POWER: https://power.larc.nasa.gov/
- Uploaded CSV datasets
- Explicitly labeled `SYNTHETIC_DEVELOPMENT_SAMPLE` data

The checked-in local collection for this audit is genuine NASA POWER daily
data for Bengaluru, Delhi, Mumbai, Chennai, Kolkata, and Hyderabad from
2024-01-01 through 2024-12-31. It contains 366 rows per city (2,196 total),
has no missing climate values or duplicate city/date keys, and is labeled
`NASA_POWER_API`. It is stored under
`data/raw/nasa_power_2024_six_cities/`.

The legacy 792-row processed development sample is labeled
`SYNTHETIC_DEVELOPMENT_SAMPLE`; when genuine observations are available, the
dashboard and model loader exclude those synthetic rows from analysis. The
separate 10-row Bengaluru NASA POWER fixture in HDFS is a smoke-test dataset;
it is not part of the 2,196-row dashboard dataset.

The Dataset Management page can request genuine daily NASA POWER data for the
six supported cities from 1981-01-01 through the current date. Collection is
separate from dashboard filtering. Exact existing city/date files are reused;
overlapping NASA observations are excluded before new rows are saved, and
Spark cleaning writes collision-safe processed CSV and Parquet outputs.

## 9. Free deployment on Streamlit Community Cloud

The public dashboard runs without Docker, Hadoop, HDFS, or Spark. Its cloud
entrypoint is `streamlit_app.py`; root `requirements.txt` contains only the
Python dependencies needed by the dashboard, analytics, model, and CSV/PDF
exports. The bundled genuine NASA POWER CSV and the rainfall-estimator files
must be present in the GitHub repository.

To deploy:

1. Push this project to a GitHub repository. Confirm that
   `data/raw/nasa_power_2024_six_cities/nasa_power_india_6cities_2024.csv`,
   `models/rainfall_estimator_nasa_power.joblib`, and
   `data/predictions/model_metrics_nasa_power.json` are included.
2. In Streamlit Community Cloud, choose **Create app**, select the repository
   and branch, set **Main file path** to `streamlit_app.py`, and choose Python
   3.12 in the advanced settings to match the tested dependency versions.
3. Use the public app URL slug
   `climate-monitoring-big-data-analytics`. Check the generated URL before
   publishing and keep personal names and usernames out of the app name.
4. Deploy. The Community Cloud build installs dependencies from the root
   `requirements.txt`; `.streamlit/config.toml` provides the dashboard theme.

The public app loads the bundled NASA POWER observations and model from the
repository. Filters, analysis, rainfall estimation and CSV/PDF exports operate
on that data. Dataset Management supports in-memory CSV validation and
download. New collection, writes to local files, and HDFS uploads are not
connected to the public deployment; Community Cloud's filesystem is temporary.

The Big Data Processing page explicitly labels HDFS, WebHDFS, Docker and Spark
as local integrations that are not connected to the public deployment. It does
not probe `localhost`, silently substitute local dashboard rows for HDFS
input, or pretend a cloud Spark job has run.

For local development with Hadoop/Spark and the full test suite, install
`requirements-local.txt` instead. It layers PySpark and pytest onto the same
runtime dependencies and leaves the existing Docker/HDFS/Spark workflow
available. Keep `.env`, `.streamlit/secrets.toml`, and other credentials out
of GitHub; `.env.example` contains placeholders only.

## 10. Installation

### macOS

```bash
xcode-select --install
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
eval "$(/opt/homebrew/bin/brew shellenv)"
brew install python@3.12
brew install --cask temurin@17 docker-desktop visual-studio-code
```

On Apple Silicon, the Hadoop Compose services use `linux/amd64`. Complete
Docker Desktop's first-run setup and enable its x86_64/amd64 emulation
(Rosetta) option if Docker reports that it is unavailable. Do not start the
Compose services until `docker info` succeeds.

Create and activate the project environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-local.txt
```

Set Java for Spark:

```bash
export JAVA_HOME="$HOME/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home"
export PATH="$JAVA_HOME/bin:$PATH"
export PYSPARK_PYTHON="$PWD/.venv/bin/python"
export PYSPARK_DRIVER_PYTHON="$PWD/.venv/bin/python"
```

## 11. Hadoop HDFS

Start Docker Desktop first, then run:

```bash
docker info --format 'Docker Engine {{.ServerVersion}}'
docker compose -f docker/docker-compose.yml up -d
docker compose -f docker/docker-compose.yml ps
```

Open the NameNode UI:

```text
http://localhost:9870
```

Create HDFS directories through the NameNode container:

```bash
docker compose -f docker/docker-compose.yml exec namenode \
  bash -lc '/opt/hadoop/bin/hdfs dfs -mkdir -p \
  /climate/raw /climate/processed /climate/analytics /climate/predictions'
```

Stop Hadoop:

```bash
docker compose -f docker/docker-compose.yml down
```

`docker compose down` preserves the named HDFS volumes. Avoid `docker compose
down -v` unless you explicitly intend to erase NameNode and DataNode storage.

### HDFS verification commands

After Docker reports a running engine and both services are up, run Hadoop
commands inside the NameNode container:

```bash
docker compose -f docker/docker-compose.yml exec namenode hdfs dfs -ls /
docker compose -f docker/docker-compose.yml exec namenode \
  hdfs dfs -mkdir -p /climate/raw /climate/processed
```

For a real upload/read-back check, use a unique filename so an existing HDFS
file is never replaced:

```bash
DATASET=bengaluru_nasa_power_2024-01-01_2024-01-10.csv
LOCAL_DATASET="data/raw/$DATASET"
VERIFY_NAME="hdfs-check-$(date +%s).csv"
HDFS_FILE="/climate/raw/$VERIFY_NAME"
LOCAL_VERIFY_DIR="$(mktemp -d)"
docker compose -f docker/docker-compose.yml exec -T namenode \
  hdfs dfs -put "/climate/data/raw/$DATASET" "$HDFS_FILE"
docker compose -f docker/docker-compose.yml exec namenode \
  hdfs dfs -cat "$HDFS_FILE" | head
docker compose -f docker/docker-compose.yml exec -T namenode \
  hdfs dfs -get "$HDFS_FILE" "/tmp/$VERIFY_NAME"
docker compose -f docker/docker-compose.yml cp \
  "namenode:/tmp/$VERIFY_NAME" "$LOCAL_VERIFY_DIR/$VERIFY_NAME"
cmp "$LOCAL_DATASET" "$LOCAL_VERIFY_DIR/$VERIFY_NAME"
```

The upload intentionally omits `-f`; if the destination already exists,
`hdfs dfs -put` fails instead of overwriting it.

### Host-side Spark on macOS

The Hadoop NameNode advertises its DataNode block-transfer host to clients.
This project publishes DataNode transfer port 9866 on the Mac and has verified
host Spark using that port. If the host cannot resolve `datanode`, add this
line to `/etc/hosts`:

```text
127.0.0.1 datanode
```

Edit with `sudo nano /etc/hosts` if needed. Verify with:

```bash
python -c 'import socket; print(socket.gethostbyname("datanode"))'
nc -vz datanode 9866
```

The expected address is `127.0.0.1` and the transfer-port check should succeed
while the DataNode container is running. To roll back, remove only the
`127.0.0.1 datanode` line that you added. This host mapping is not needed by
Compose Spark, which reaches the DataNode over the Compose network.

### Run the Spark-on-HDFS pipeline

Both host-side PySpark and the Compose Spark service can run the same pipeline.
Choose an unused HDFS output path; the pipeline uses `errorifexists` and will
not overwrite an existing output.

Host-side PySpark:

```bash
OUTPUT_PATH="/climate/processed/nasa_power_six_city_$(date +%s).parquet"
.venv/bin/python processing/hdfs_pipeline.py \
  --input /climate/raw/nasa_power_india_6cities_2024.csv \
  --output "$OUTPUT_PATH"
```

Compose Spark:

```bash
OUTPUT_PATH="/climate/processed/nasa_power_six_city_compose_$(date +%s).parquet"
docker compose -f docker/docker-compose.yml exec spark \
  /opt/spark/bin/spark-submit --master 'local[*]' \
  --conf spark.ui.enabled=false \
  processing/hdfs_pipeline.py \
  --input /climate/raw/nasa_power_india_6cities_2024.csv \
  --output "$OUTPUT_PATH"
docker compose -f docker/docker-compose.yml exec namenode \
  hdfs dfs -ls /climate/processed
```

The pipeline reads the raw CSV from HDFS, cleans and aggregates it with Spark
SQL, writes Parquet to HDFS, reads that Parquet back, and verifies both row
counts and exact aggregate-row contents.

### Verified integration status

Verified on this Mac:

- Docker Engine 29.10.1 and Compose 5.8.1 are available; NameNode, DataNode,
  and Compose Spark are healthy. HDFS reports one live DataNode.
- WebHDFS on port 9870 responds. The 181,933-byte six-city NASA CSV was
  uploaded to `/climate/raw/nasa_power_india_6cities_2024.csv` and retrieved
  byte-for-byte (SHA-256
  `8db78806eec3739479e575962e3218387f7db28cec21fafaf878bc53f3803410`).
- The 10-row Bengaluru smoke-test CSV remains a separate file in
  `/climate/raw`; it was not replaced by the annual dataset.
- Host PySpark read all 2,196 HDFS rows, cleaned 2,196 rows, wrote 72
  city-month Parquet records to
  `/climate/processed/nasa_power_2024_six_cities_monthly_host_spark_verified.parquet`,
  read them back, and verified exact row contents. Compose Spark integration
  tests also processed the 10-row fixture and 2,196-row six-city dataset.
- Local Spark wrote and reread 2,196 processed CSV and Parquet rows. The
  dashboard selects 2,196 genuine records across six cities and reports the
  792 excluded legacy synthetic rows.
- The new estimator selects among four candidate regressors by mean MAE on
  expanding-window chronological folds within its training partition, then
  evaluates the chosen estimator once on the later untouched holdout. For the
  checked-in 2024 dataset, Gradient Boosting with Huber loss was selected.
  Holdout dates are 2024-10-21–2024-12-31 (432 rows): model MAE 2.5131 mm,
  RMSE 7.4692 mm, and R² 0.4130; previous-day baseline MAE 2.8814 mm,
  RMSE 11.0256 mm, and R² -0.2790. However, mean training-fold MAE is
  6.8747 mm versus 6.6547 mm for the baseline. The lower holdout MAE is
  therefore not consistent evidence of general improvement; more years are
  needed. The previous 2024 Random Forest artifact is preserved separately.

The dashboard checks Docker/Compose, HDFS RPC, WebHDFS, Compose Spark health,
and host Spark HDFS reads using live service results; it reports connection
errors rather than assuming success. Its storage tables use WebHDFS recursive
content summaries to report nested directory/file counts, logical bytes, and
replica space consumed.

## 12. Execution

Generate clearly labeled development sample data:

```bash
python ingestion/collect_data.py \
  --cities Bengaluru Delhi \
  --start-date 2024-01-01 \
  --end-date 2024-12-31 \
  --development-sample
```

Run the synthetic end-to-end pipeline:

```bash
python run_pipeline.py \
  --cities Bengaluru Delhi \
  --start-date 2024-01-01 \
  --end-date 2024-12-31 \
  --development-sample
```

Train with existing processed CSV files:

```bash
python prediction/train_model.py
```

Start Streamlit:

```bash
streamlit run dashboard/app.py
```

Open:

```text
http://localhost:8501
```

### Dashboard views

- **Overview:** selected-period KPIs, completeness against expected city-days,
  city comparisons, wettest observed month, temperature-humidity association,
  temperature ranges and IQR outliers. Missing values are distinct from
  observed zero rainfall.
- **Climate Monitoring:** use the shared sidebar to select an observed year or
  a custom date range spanning years, and select multiple cities. The available
  minimum/maximum dates and years are derived from loaded observations. Inspect
  daily, weekly, monthly or yearly trends; temperature/humidity are averaged
  from daily observations and rainfall is summed, with all-missing intervals
  remaining missing. Click city legend entries to show or hide series. Download
  the actual filtered records as CSV or generate a PDF with period summaries,
  city comparisons, monthly trends, insights, anomaly findings, completeness
  methodology, model limitations and rendered charts.
- Climate year choices are derived from explicitly sourced observation rows;
  synthetic development samples and records with unknown source are not exposed
  as available observation years.
- **Climate Analytics:** monthly and seasonal patterns, temperature range and
  sample-standard-deviation comparisons by city, Pearson correlations, and
  city-specific 1.5x-IQR rainfall and temperature anomaly screening. Groups
  with fewer than four valid observations are not screened. Correlation is
  descriptive and does not imply causation; statistical outliers are not
  confirmed extreme weather events.
- **Rainfall Estimation:** compare an observed-date estimate with rainfall
  observed that day, and review MAE, RMSE and R² against the previous-day
  baseline. The model uses same-day weather and prior rainfall, so it is not a
  future forecast. Chronological training-fold and untouched holdout results
  are both displayed, including when cross-validation fails to beat baseline.
- **Big Data Processing:** inspect live WebHDFS storage and Docker/Hadoop/Spark
  status. Raw HDFS input, processed/aggregated HDFS output, the loaded local
  dashboard dataset and the separately filtered dashboard result are labeled
  distinctly. Select a raw HDFS CSV to run Spark SQL and inspect measured
  input, cleaned, aggregate and verified Parquet record counts, execution time
  and output preview; the HDFS job does not fall back to local processing.
- **Dataset Management:** inspect active dataset details and validation;
  collect multi-year NASA POWER data separately from filters; Spark-process
  newly collected raw files; validate uploaded CSVs; and track local and
  optional HDFS status.

All climate charts and summary findings are calculated from the selected records.
Completeness is the number of city-days with temperature, humidity, rainfall
and wind speed present divided by selected cities multiplied by calendar days
in the selected range. Missing city-days and incomplete observed days are
reported separately; zero rainfall is a valid observation.
Spark timings and HDFS output counts are shown only after a processing run has
completed and its Parquet read-back has been verified.

## 13. Testing

```bash
pytest -q
python -m compileall -q .
docker compose -f docker/docker-compose.yml config
```

The test suite covers ingestion, cleaning, Spark processing, HDFS behavior,
model training/evaluation/prediction, and dashboard data loading.

Run the opt-in live HDFS/host/Compose Spark checks only while Docker and Hadoop
are running:

```bash
RUN_HDFS_INTEGRATION_TESTS=1 pytest -q tests/test_hdfs_pipeline_integration.py
```

The default test run skips live HDFS/host/Compose Spark checks unless explicitly
enabled with `RUN_HDFS_INTEGRATION_TESTS=1`.

## 14. Prediction Interpretation

The current model estimates same-day rainfall from city, same-day temperature,
humidity and wind observations, prior observed rainfall lags, month, and
day-of-year. It is not a future forecast without forecast weather inputs and
must not be interpreted as one. The holdout metrics above describe this
specific chronological 2024 evaluation only.

## 15. Expected Output

- Raw data: `data/raw/`
- Processed CSV and Parquet: `data/processed/`
- Versioned NASA model: `models/rainfall_random_forest_nasa_power_2024.joblib`
- Metrics: `data/predictions/model_metrics_nasa_power_2024.json`
- Interactive dashboard: `http://localhost:8501`
- HDFS directories:
  - `/climate/raw`
  - `/climate/processed`
  - `/climate/analytics`
  - `/climate/predictions`

## 16. HDFS and Spark Status

The dashboard reports live service status. It does not label unavailable HDFS
or Docker as successful. Start Docker Desktop and Hadoop containers before
checking real HDFS storage operations.

## 17. Screenshots

Add project-evaluation screenshots to this section:

1. Dashboard overview
2. Climate monitoring charts
3. Rainfall prediction and metrics
4. Analytics and anomalies
5. Big Data Processing status
6. Dataset upload and download
7. Hadoop NameNode UI
8. Spark processing output
