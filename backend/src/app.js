const express = require("express");
const bodyParser = require("body-parser");
const cors = require("cors");

const { connectDB, SensorModel } = require("./db");
const { initSerial } = require("./serial");

const app = express();
app.use(bodyParser.json());
app.use(cors());

// Test API for Postman
app.post("/api/sensor", async (req, res) => {
  try {
    const data = req.body;
    await SensorModel.create(data);

    // optional: call ML API directly
    const { getPrediction } = require("./mlClient");
    const prediction = await getPrediction(data);

    // optional: save to Firebase
    const { db } = require("./firebase");
    await db.ref("predictions").push({
      ...prediction,
      timestamp: new Date().toISOString()
    });

    res.json({ message: "Data stored", prediction });
  } catch (err) {
    console.error("Error:", err.message);
    res.status(500).json({ error: "Failed to process data" });
  }
});

// Get last 10 sensor readings
app.get("/api/sensors", async (req, res) => {
  const data = await SensorModel.find().sort({ timestamp: -1 }).limit(10);
  res.json(data);
});

connectDB().then(() => initSerial());
app.listen(4000, () => console.log("🚀 Backend running on port 4000"));
