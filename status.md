# ml_api folder 

1. Install Dependencies
pip install -r requirements.txt

2. Project Deployment
uvicorn api:app --host 0.0.0.0 --port 5000

# backend 
 
1. Install Dependencies
npm init -y
npm install express mongoose axios serialport body-parser cors firebase-admin
npm install -D nodemon

2. Project Deployment
node src/app.js

# frontend

1. Install Dependencies
npm create vite@latest . -- --template react-ts
npm install axios
npm install

2. Project Deployment
npm run dev

