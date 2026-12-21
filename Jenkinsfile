// CI/CD pipeline for the flight price API
// Needs: Docker and kubectl on the Jenkins machine, and a Jenkins credential
// with id 'dockerhub-creds' (username + password/token for Docker Hub).
pipeline {
    agent any

    environment {
        IMAGE = "amanmanish/flight-price-api"
        TAG   = "${env.BUILD_NUMBER}"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Install dependencies') {
            steps {
                sh '''
                    python3 -m venv venv
                    . venv/bin/activate
                    pip install -r requirements-dev.txt
                '''
            }
        }

        stage('Train model') {
            steps {
                sh '. venv/bin/activate && python src/train_regression.py && python src/train_classification.py'
            }
        }

        stage('Test') {
            steps {
                sh '. venv/bin/activate && pytest -v tests/'
            }
        }

        stage('Build Docker image') {
            steps {
                sh 'docker build -t $IMAGE:$TAG -t $IMAGE:latest .'
            }
        }

        stage('Push Docker image') {
            steps {
                withCredentials([usernamePassword(credentialsId: 'dockerhub-creds',
                                                  usernameVariable: 'DOCKER_USER',
                                                  passwordVariable: 'DOCKER_PASS')]) {
                    sh '''
                        echo "$DOCKER_PASS" | docker login -u "$DOCKER_USER" --password-stdin
                        docker push $IMAGE:$TAG
                        docker push $IMAGE:latest
                    '''
                }
            }
        }

        stage('Deploy to Kubernetes') {
            steps {
                sh '''
                    kubectl apply -f k8s/deployment.yml
                    kubectl set image deployment/flight-price-api flight-price-api=$IMAGE:$TAG
                    kubectl rollout status deployment/flight-price-api --timeout=120s
                '''
            }
        }
    }

    post {
        success { echo "Deployed $IMAGE:$TAG" }
        failure { echo 'Pipeline failed - the running version was not changed' }
    }
}
