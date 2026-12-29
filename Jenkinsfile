pipeline {
    agent any
    stages {
        stage('Install') {
            steps {
                sh 'python3.11 -m venv .venv && .venv/bin/pip install .'
            }
        }
        stage('Test') {
            steps {
                sh '.venv/bin/pytest -q --junitxml=reports/junit.xml'
            }
        }
        stage('Train and verify') {
            steps {
                sh '.venv/bin/python -m voyage.model validate'
                sh '.venv/bin/python -m voyage.model train'
                sh '.venv/bin/python -m voyage.model verify'
            }
        }
        stage('Build image') {
            steps {
                sh 'docker build -t voyage-mlops:ci .'
            }
        }
    }
    post {
        always {
            junit allowEmptyResults: true, testResults: 'reports/junit.xml'
            archiveArtifacts allowEmptyArchive: true, artifacts: 'artifacts/metrics.json'
        }
    }
}
