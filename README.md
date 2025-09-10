# Movie Sentiment Analysis App

A production-grade movie sentiment analysis application with advanced ML models, TMDb integration, and modern frontend animations.

## 🚀 Features

- **Advanced ML Models**: DistilBERT fine-tuned on multiple datasets (IMDb, Amazon, Sentiment140, GoEmotions)
- **High-Performance Inference**: Batched async prediction with ONNX optimization
- **TMDb Integration**: Automatic movie metadata and poster sync
- **Modern Frontend**: GSAP animations, dark/light theme, PWA support
- **Production Ready**: Docker, Kubernetes, Redis caching, rate limiting
- **MLOps**: MLflow tracking, model versioning, automated retraining
- **Comprehensive Testing**: Unit tests, integration tests, load testing with k6

## 📋 Prerequisites

- Python 3.8+
- Docker & Docker Compose
- Kubernetes cluster (for production)
- Redis
- PostgreSQL (or SQLite for development)
- TMDb API key

## 🛠️ Quick Start

### 1. Clone and Setup

```bash
git clone <repository-url>
cd movie-sentiment-app

# Copy environment template
cp env.sample .env

# Edit .env with your configuration
# Set TMDB_API_KEY, DATABASE_URL, REDIS_URL, etc.
```

### 2. Development Mode

```bash
# Install dependencies
pip install -r requirements.txt

# Start development environment
docker-compose up -d

# Run database migrations
alembic upgrade head

# Start Celery worker
celery -A backend.tasks worker -l info

# Start Celery beat (scheduler)
celery -A backend.tasks beat -l info

# Start MLflow UI (optional)
mlflow ui --port 5001
```

### 3. Production Deployment

```bash
# Deploy to Kubernetes
./scripts/deploy.sh deploy

# Check status
./scripts/deploy.sh status

# View logs
./scripts/deploy.sh logs
```

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   FastAPI       │    │   PostgreSQL    │
│   (PWA + GSAP)  │◄──►│   (API Server)  │◄──►│   (Database)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   Celery        │    │   Redis         │
                       │   (Workers)     │◄──►│   (Cache/Queue) │
                       └─────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   MLflow        │    │   TMDb API      │
                       │   (ML Ops)      │    │   (Metadata)    │
                       └─────────────────┘    └─────────────────┘
```

## 📁 Project Structure

```
movie-sentiment-app/
├── backend/                 # FastAPI backend
│   ├── api/                # API endpoints
│   ├── db/                 # Database models and schemas
│   ├── model/              # ML models and training
│   │   ├── artifacts/      # Model artifacts
│   │   ├── train_distilbert.py
│   │   ├── export_onnx.py
│   │   └── serve.py
│   ├── tasks.py            # Celery tasks
│   └── main.py             # FastAPI app
├── frontend/               # Frontend application
│   ├── index.html
│   ├── app.js
│   ├── gsap.js
│   ├── styles.css
│   ├── sw.js              # Service worker
│   └── manifest.json      # PWA manifest
├── scripts/               # Utility scripts
│   ├── sync_tmdb.py
│   ├── deploy.sh
│   └── run_tests.py
├── tests/                 # Test files
├── k6/                    # Load testing
├── k8s/                   # Kubernetes manifests
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## 🔧 Configuration

### Environment Variables

```bash
# Database
DATABASE_URL="postgresql://user:password@localhost/movi_db"

# Redis
REDIS_URL="redis://localhost:6379/0"

# TMDb API
TMDB_API_KEY="your_tmdb_api_key"

# MLflow
MLFLOW_TRACKING_URI="http://localhost:5001"

# Model Configuration
DEVICE="cpu"  # or "cuda"
BATCH_SIZE=16
BATCH_INTERVAL_MS=100

# CORS
CORS_ORIGINS="http://localhost:3000,http://localhost:8000"
```

## 🤖 Model Training

### Train New Model

```bash
# Train DistilBERT model
python backend/model/train_distilbert.py \
    --datasets imdb,amazon,sent140,goemotions \
    --output backend/model/artifacts/distilbert_v2 \
    --mlflow

# Export to ONNX
python backend/model/export_onnx.py \
    --model-path backend/model/artifacts/distilbert_v2 \
    --output backend/model/artifacts/distilbert_v2.onnx
```

### Model Performance

- **F1 Score**: ≥85% on holdout test set
- **Inference Latency**: ≤200ms (CPU) / ≤50ms (GPU)
- **Throughput**: 1000+ requests/minute
- **Memory Usage**: <2GB RAM

## 🧪 Testing

### Run Tests

```bash
# Run all tests
python scripts/run_tests.py

# Run specific test categories
pytest tests/test_api.py -v
pytest tests/test_model.py -v

# Run load tests
k6 run k6/load_test.js
```

### Test Coverage

- Unit tests: API endpoints, model inference
- Integration tests: Database operations, Celery tasks
- Load tests: Performance under stress
- E2E tests: Complete user workflows

## 📊 Monitoring

### Metrics

- **API Metrics**: Request latency, error rate, throughput
- **Model Metrics**: Prediction confidence, accuracy
- **System Metrics**: CPU, memory, disk usage
- **Business Metrics**: User engagement, review volume

### Dashboards

- MLflow UI: Model experiments and registry
- Prometheus: System and application metrics
- Grafana: Custom dashboards (optional)

## 🔒 Security

### Features

- Rate limiting (SlowAPI)
- CORS protection
- Input validation
- SQL injection prevention
- XSS protection
- CSRF protection

### Best Practices

- Secrets management via Kubernetes secrets
- Regular security updates
- Input sanitization
- Audit logging
- GDPR compliance

## 🚀 Deployment

### Docker

```bash
# Build image
docker build -t movie-sentiment:latest .

# Run with docker-compose
docker-compose up -d
```

### Kubernetes

```bash
# Deploy to cluster
./scripts/deploy.sh deploy

# Scale application
kubectl scale deployment movie-sentiment-api --replicas=3

# Update image
kubectl set image deployment/movie-sentiment-api \
    movie-sentiment-api=your-registry/movie-sentiment:v2.0.0
```

### Production Checklist

- [ ] Set up monitoring and alerting
- [ ] Configure log aggregation
- [ ] Set up backup strategy
- [ ] Configure SSL/TLS
- [ ] Set up CI/CD pipeline
- [ ] Configure auto-scaling
- [ ] Set up disaster recovery

## 📈 Performance Optimization

### Backend

- Redis caching for frequent queries
- Database connection pooling
- Async request handling
- Model batching
- ONNX optimization

### Frontend

- PWA caching
- Lazy loading
- Image optimization
- CDN integration
- Service worker

## 🔄 CI/CD Pipeline

### GitHub Actions

```yaml
# .github/workflows/ci.yml
name: CI/CD Pipeline
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Run tests
        run: python scripts/run_tests.py
      - name: Run load tests
        run: k6 run k6/load_test.js
```

## 🐛 Troubleshooting

### Common Issues

1. **Database Connection**: Check DATABASE_URL and ensure PostgreSQL is running
2. **Redis Connection**: Verify REDIS_URL and Redis service status
3. **TMDb API**: Ensure TMDB_API_KEY is valid and has sufficient quota
4. **Model Loading**: Check model artifacts exist in backend/model/artifacts/
5. **Memory Issues**: Increase container memory limits or reduce batch size

### Debug Commands

```bash
# Check logs
kubectl logs -n movie-sentiment -l app=movie-sentiment-api

# Debug database
kubectl exec -it -n movie-sentiment deployment/postgres -- psql -U postgres

# Check Redis
kubectl exec -it -n movie-sentiment deployment/redis -- redis-cli

# Test API
curl http://localhost:8000/health
```

## 📚 API Documentation

### Endpoints

- `GET /health` - Health check
- `POST /predict` - Single text prediction
- `POST /batch-predict` - Batch text prediction
- `GET /movies` - List movies
- `POST /movies/{id}/reviews` - Create review
- `GET /movies/{id}/reviews` - Get movie reviews
- `GET /movies/{id}/summary` - Get movie summary
- `GET /search/tmdb` - Search TMDb
- `POST /sync/tmdb` - Sync movie from TMDb

### Example Usage

```bash
# Predict sentiment
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "This movie is amazing!"}'

# Batch predict
curl -X POST "http://localhost:8000/batch-predict" \
     -H "Content-Type: application/json" \
     -d '{"texts": ["Great movie!", "Terrible acting", "Loved it!"]}'
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Hugging Face for transformer models
- TMDb for movie metadata
- FastAPI for the web framework
- GSAP for animations
- MLflow for MLOps

## 📞 Support

For support, please open an issue or contact the development team.

---

**Note**: This is a production-ready application with comprehensive features. Make sure to review all configuration options and security settings before deploying to production.