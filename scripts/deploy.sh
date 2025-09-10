#!/bin/bash
# Deployment script for Movie Sentiment Analysis

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
NAMESPACE="movie-sentiment"
IMAGE_NAME="movie-sentiment"
IMAGE_TAG="latest"
REGISTRY="your-registry.com"

# Functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check if kubectl is installed
    if ! command -v kubectl &> /dev/null; then
        log_error "kubectl is not installed"
        exit 1
    fi
    
    # Check if docker is installed
    if ! command -v docker &> /dev/null; then
        log_error "docker is not installed"
        exit 1
    fi
    
    # Check if helm is installed (optional)
    if ! command -v helm &> /dev/null; then
        log_warning "helm is not installed (optional for some features)"
    fi
    
    log_success "Prerequisites check passed"
}

build_image() {
    log_info "Building Docker image..."
    
    docker build -t ${IMAGE_NAME}:${IMAGE_TAG} .
    
    if [ ! -z "$REGISTRY" ]; then
        docker tag ${IMAGE_NAME}:${IMAGE_TAG} ${REGISTRY}/${IMAGE_NAME}:${IMAGE_TAG}
        docker push ${REGISTRY}/${IMAGE_NAME}:${IMAGE_TAG}
        log_success "Image pushed to registry"
    else
        log_success "Image built locally"
    fi
}

create_namespace() {
    log_info "Creating namespace..."
    
    kubectl apply -f k8s/namespace.yaml
    log_success "Namespace created"
}

create_secrets() {
    log_info "Creating secrets..."
    
    # Check if secrets file exists
    if [ ! -f "k8s/secret.yaml" ]; then
        log_warning "Secret file not found, creating template..."
        cat > k8s/secret.yaml << EOF
apiVersion: v1
kind: Secret
metadata:
  name: movie-sentiment-secrets
  namespace: movie-sentiment
type: Opaque
data:
  tmdb-api-key: $(echo -n "your_tmdb_api_key" | base64)
  secret-key: $(echo -n "your_secret_key" | base64)
  postgres-password: $(echo -n "postgres" | base64)
  redis-password: $(echo -n "" | base64)
EOF
        log_warning "Please update k8s/secret.yaml with your actual secrets"
    fi
    
    kubectl apply -f k8s/secret.yaml
    log_success "Secrets created"
}

deploy_database() {
    log_info "Deploying PostgreSQL..."
    kubectl apply -f k8s/postgres.yaml
    
    log_info "Deploying Redis..."
    kubectl apply -f k8s/redis.yaml
    
    log_info "Waiting for database services to be ready..."
    kubectl wait --for=condition=available --timeout=300s deployment/postgres -n ${NAMESPACE}
    kubectl wait --for=condition=available --timeout=300s deployment/redis -n ${NAMESPACE}
    
    log_success "Database services deployed"
}

deploy_application() {
    log_info "Deploying application..."
    
    # Update image in deployment files
    if [ ! -z "$REGISTRY" ]; then
        sed -i "s|movie-sentiment:latest|${REGISTRY}/${IMAGE_NAME}:${IMAGE_TAG}|g" k8s/api.yaml
        sed -i "s|movie-sentiment:latest|${REGISTRY}/${IMAGE_NAME}:${IMAGE_TAG}|g" k8s/worker.yaml
    fi
    
    kubectl apply -f k8s/configmap.yaml
    kubectl apply -f k8s/api.yaml
    kubectl apply -f k8s/worker.yaml
    
    log_info "Waiting for application to be ready..."
    kubectl wait --for=condition=available --timeout=300s deployment/movie-sentiment-api -n ${NAMESPACE}
    kubectl wait --for=condition=available --timeout=300s deployment/movie-sentiment-worker -n ${NAMESPACE}
    
    log_success "Application deployed"
}

deploy_ingress() {
    log_info "Deploying ingress..."
    
    kubectl apply -f k8s/ingress.yaml
    
    log_success "Ingress deployed"
}

run_migrations() {
    log_info "Running database migrations..."
    
    # Get a pod to run migrations
    POD_NAME=$(kubectl get pods -n ${NAMESPACE} -l app=movie-sentiment-api -o jsonpath='{.items[0].metadata.name}')
    
    if [ ! -z "$POD_NAME" ]; then
        kubectl exec -n ${NAMESPACE} $POD_NAME -- alembic upgrade head
        log_success "Database migrations completed"
    else
        log_warning "No API pod found, skipping migrations"
    fi
}

check_health() {
    log_info "Checking application health..."
    
    # Get service URL
    SERVICE_URL=$(kubectl get service movie-sentiment-api-service -n ${NAMESPACE} -o jsonpath='{.spec.clusterIP}')
    
    if [ ! -z "$SERVICE_URL" ]; then
        # Port forward to test health
        kubectl port-forward -n ${NAMESPACE} service/movie-sentiment-api-service 8080:8000 &
        PF_PID=$!
        
        sleep 5
        
        if curl -f http://localhost:8080/health > /dev/null 2>&1; then
            log_success "Application is healthy"
        else
            log_error "Application health check failed"
        fi
        
        kill $PF_PID 2>/dev/null || true
    else
        log_warning "Could not determine service URL"
    fi
}

show_status() {
    log_info "Deployment status:"
    
    echo ""
    echo "Pods:"
    kubectl get pods -n ${NAMESPACE}
    
    echo ""
    echo "Services:"
    kubectl get services -n ${NAMESPACE}
    
    echo ""
    echo "Ingress:"
    kubectl get ingress -n ${NAMESPACE}
    
    echo ""
    echo "To access the application:"
    echo "  kubectl port-forward -n ${NAMESPACE} service/movie-sentiment-api-service 8000:8000"
    echo "  Then visit: http://localhost:8000"
}

cleanup() {
    log_info "Cleaning up deployment..."
    
    kubectl delete namespace ${NAMESPACE} --ignore-not-found=true
    
    log_success "Cleanup completed"
}

# Main script
case "${1:-deploy}" in
    "deploy")
        check_prerequisites
        build_image
        create_namespace
        create_secrets
        deploy_database
        deploy_application
        run_migrations
        check_health
        show_status
        ;;
    "build")
        check_prerequisites
        build_image
        ;;
    "cleanup")
        cleanup
        ;;
    "status")
        show_status
        ;;
    "logs")
        kubectl logs -n ${NAMESPACE} -l app=movie-sentiment-api --tail=100 -f
        ;;
    "shell")
        POD_NAME=$(kubectl get pods -n ${NAMESPACE} -l app=movie-sentiment-api -o jsonpath='{.items[0].metadata.name}')
        kubectl exec -it -n ${NAMESPACE} $POD_NAME -- /bin/bash
        ;;
    *)
        echo "Usage: $0 {deploy|build|cleanup|status|logs|shell}"
        echo ""
        echo "Commands:"
        echo "  deploy  - Deploy the complete application (default)"
        echo "  build   - Build and push Docker image"
        echo "  cleanup - Remove all resources"
        echo "  status  - Show deployment status"
        echo "  logs    - Show application logs"
        echo "  shell   - Open shell in API pod"
        exit 1
        ;;
esac
