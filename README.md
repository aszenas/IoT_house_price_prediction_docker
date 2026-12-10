# House Price Prediction Platform

## Project Overview

This project implements an end-to-end machine learning platform for house price prediction and analytics, deployed using Docker Swarm.

The application allows users to estimate property prices based on geographical information and property characteristics using a pre-trained machine learning model. Prediction requests and results are stored in a PostgreSQL database and visualized through an interactive Streamlit application.

The project is developed as part of a Cloud Computing university course, with a focus on containerization, service orchestration, scalability, fault tolerance, and persistent data storage.

## Main Features

- Data preprocessing and train-validation-test splitting
- Training and evaluation of two machine learning configurations
- Model selection based on validation performance
- Final model evaluation using an independent test dataset
- Model serving through a REST API
- Property price prediction through an interactive web application
- Persistent storage of datasets, model metadata, evaluation metrics, and inference logs
- Interactive dashboards for dataset analysis, model performance, and prediction history
- Containerized deployment using Docker Swarm

## System Architecture

The application consists of three main services:

| Service | Technology | Responsibility |
|---|---|---|
| Frontend | Streamlit | User interface and analytics dashboards |
| Backend | FastAPI | Model serving, REST API, and database operations |
| Database | PostgreSQL | Persistent data storage |

The machine learning training pipeline is executed offline. The selected model is packaged as part of the backend Docker image.

## Dataset

The project uses the King County House Sales dataset, which contains historical property sales and property characteristics from King County, Washington, USA.

Source: [House Sales in King County, USA – Kaggle](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction)

The predictions are intended for educational purposes and do not represent current real estate market prices.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Streamlit
- Plotly
- PostgreSQL
- SQLAlchemy
- Docker
- Docker Swarm
- Cloudflare Tunnel

## Deployment

The application will be deployed as a Docker Swarm stack with replicated backend services, overlay networking, persistent database storage, health checks, and automatic service recovery.

## Project Status

Under development.

## License

This project is licensed under the MIT License.