# House Price Prediction Platform

## Project Overview

This project implements a containerized machine learning platform for house price prediction and analytics, deployed using Docker Swarm as part of a university Cloud Computing course.

Users can estimate property prices using a pre-trained Ridge Regression model, store and retrieve predictions, explore the dataset, and compare model performance through an interactive web application. The main focus is containerization, service orchestration, scalability, automatic recovery, and persistent storage.

## System Architecture

```mermaid
flowchart TD
    U[User / Browser] -->|HTTPS| T[Cloudflare Quick Tunnel]
    T -->|Port 8501| I[Swarm ingress]
    subgraph S[Docker Swarm - single node]
        I --> F[Frontend - Streamlit<br/>2 replicas]
        F -->|frontend_network - HTTP 8000| B[Backend - FastAPI<br/>2 replicas]
        B -->|database_network - TCP 5432| D[Database - PostgreSQL<br/>1 replica]
        D --- V[(postgres_data volume)]
        K[Docker Secret] -.-> B
        K -.-> D
    end
```

| Service | Technology | Responsibility | Replicas |
|---|---|---|---:|
| Frontend | Streamlit, Plotly | User interface and analytics dashboards | 2 |
| Backend | FastAPI, scikit-learn, psycopg | REST API, model inference and database operations | 2 |
| Database | PostgreSQL | Persistent storage of dataset records, model metadata, metrics and predictions | 1 |

The services communicate through two overlay networks using Docker service names. Only the frontend port (8501) is published. Database credentials are managed using Docker Secrets, and PostgreSQL data is stored in a named volume. Health checks and restart policies support automatic task recovery.

## Dataset and Model

The project uses the [House Sales in King County, USA dataset](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction). After preprocessing, 21,595 records were retained. Two Ridge Regression configurations were evaluated, and the model with the lowest validation MAE was selected and evaluated on an independent test set.

Model training is performed offline. The selected model is packaged inside the backend image. Predictions are for educational purposes and do not represent current market prices.

## Prerequisites

- Docker Engine or Docker Desktop with Docker Compose and Swarm support
- Linux terminal or WSL2 with Docker integration enabled
- Git and OpenSSL
- Internet access to pull images from Docker Hub
- Cloudflared for public access
- Python 3.11 and the original dataset if rebuilding the model or preparing a new database

Run the following commands from the repository root unless otherwise specified.

## Build and Deployment

### 1. Docker images

The application images are available on Docker Hub:

| Service | Image |
|---|---|
| Frontend | `aszenas/house-price-frontend:1.0.2` |
| Backend | `aszenas/house-price-backend:1.0.0` |
| Database | `aszenas/house-price-database:1.0.0` |

The published images can be used directly. To rebuild them, first prepare the backend model artifacts if they are missing (see database preparation below), then run:

```bash
docker build -t aszenas/house-price-frontend:1.0.2 frontend
docker build -t aszenas/house-price-backend:1.0.0 backend
docker build -t aszenas/house-price-database:1.0.0 database
```

To publish rebuilt images, authenticate with `docker login`, use tags under your own registry namespace, push each image with `docker push`, and update the image references in `stack.yml`. Use new version tags for changed images.

### 2. Initialize Docker Swarm

Run once on a new Docker Engine:

```bash
docker swarm init
```

Create the database password secret once, if it does not already exist:

```bash
openssl rand -base64 32 | tr -d '\n' | docker secret create house_price_db_password -
```

If reusing an existing database volume, retain the original matching secret.

### 3. Deploy the application

Stop the development Compose stack if it is running, without deleting its volumes:

```bash
docker compose -f compose.dev.yml down
docker stack deploy -c stack.yml houseprice
docker stack services houseprice
docker stack ps houseprice
```

The expected deployment consists of five running containers: two frontend replicas, two backend replicas and one database replica.

Local application: `http://localhost:8501`

### 4. Prepare the database (first deployment only)

An existing populated Swarm volume can be reused without reseeding. A fresh volume initially contains the database schema only.

To prepare data from scratch, download the dataset to `data/raw/kc_house_data.csv`, create a Python virtual environment, install the ML and database dependencies, and run the offline preparation pipeline:

```bash
python -m pip install -r ml/requirements.txt -r database/requirements.txt
python -m ml.prepare_data
python -m ml.train
```

Create `.env` from `.env.example` and set a development database password. Start the development database and wait until it is healthy:

```bash
docker compose -f compose.dev.yml up -d database
python -m database.seed
```

From the populated development database, transfer the dataset and model records to the empty Swarm database. Existing inference history is excluded.

```bash
DB_CONTAINER=$(docker ps -q -f name=houseprice_database)
DUMP_FILE=$(mktemp)

docker compose -f compose.dev.yml exec -T database pg_dump \
  -U house_price_user -d house_price_db --data-only \
  --exclude-table-data=public.inference_logs \
  --no-owner --no-privileges > "$DUMP_FILE"
```

Check that the export succeeded and the file is non-empty before importing into an empty Swarm database:

```bash
docker exec -i "$DB_CONTAINER" psql -U house_price_user \
  -d house_price_db -v ON_ERROR_STOP=1 --single-transaction < "$DUMP_FILE"
```

After verifying the imported data, remove the temporary dump and stop the development database:

```bash
rm "$DUMP_FILE"
docker compose -f compose.dev.yml down
```

Do not repeat the import into an already populated database.

## Testing

| Test | Result |
|---|---|
| Automated model and API tests | 18 tests passed in development |
| Swarm deployment | Three services and five running containers |
| CREATE and READ | Prediction successfully created, stored and retrieved |
| Scaling | Backend scaled from 2 to 3 replicas |
| Load balancing | 30 HTTP requests distributed across three backend replicas (10 each) |
| Automatic recovery | Stopped backend container automatically replaced; 3/3 replicas restored |
| Database persistence | Existing predictions retained after database container recreation |
| Rolling update | Frontend updated from 1.0.0 to 1.0.1 with successful sampled HTTP health responses; visible application update verified in 1.0.2 |
| Public access | Application opened successfully through a public HTTPS tunnel |

Example commands for reproducing the infrastructure tests:

```bash
# Scaling
docker service scale houseprice_backend=3
docker stack services houseprice

# Automatic recovery
FAILED_CONTAINER=$(docker ps -q -f name=houseprice_backend | head -n 1)
docker stop "$FAILED_CONTAINER"
docker service ps houseprice_backend
docker stack services houseprice

# Restore the default replica count
docker service scale houseprice_backend=2

# Database persistence (verify prediction history before and after)
docker service update --force houseprice_database
```

The rolling update is configured with `parallelism: 1`, `order: start-first` and automatic rollback on failure. Screenshots and detailed test evidence are provided in the accompanying PDF documentation.

## Public Access

Start a Cloudflare Quick Tunnel in a separate terminal:

```bash
cloudflared tunnel --url http://localhost:8501
```

Public URL used during testing:

https://moral-utilities-rice-adjacent.trycloudflare.com

The URL is temporary. A new URL is generated when the tunnel is restarted, and the active URL is provided during the demonstration. Docker and the tunnel must remain running for public access.

## Known Limitations

- The deployment uses a single Swarm node; it supports container-level recovery but not physical node failure tolerance.
- PostgreSQL uses a single replica and a local persistent volume. Database recreation may cause temporary unavailability.
- Rolling updates maintain service availability in the tested HTTP samples, but active Streamlit sessions may reconnect or lose session state.
- The public tunnel is temporary, and the application has no user authentication. It is intended for demonstration with non-sensitive data.
- The model is trained on historical property sales and is not intended for current market valuation.

## Shutdown

Stop the public tunnel with `Ctrl+C`, then remove the stack if needed:

```bash
docker stack rm houseprice
```

The database volume and external Docker Secret are retained for subsequent deployments. Do not delete them if the stored data must be preserved.

## License

This project is licensed under the MIT License.
