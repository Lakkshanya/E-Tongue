const mongoose = require("mongoose");

// Schema with nested sensors object
const sensorSchema = new mongoose.Schema({
  device_id: String,
  timestamp: { type: Date, default: Date.now },
  sensors: {
    sweet: Number,
    sour: Number,
    salty: Number,
    bitter: Number,
    pungent: Number,
    astringent: Number,
    pH: Number,
    tds: Number,
    temperature: Number,
    alkaloids: Number,
    flavonoids: Number,
    tannins: Number,
    nir_1: Number,
    nir_2: Number,
    nir_3: Number,
    nir_4: Number,
    nir_5: Number
  }
});

const SensorModel = mongoose.model("Sensor", sensorSchema);

const connectDB = async () => {
  await mongoose.connect("mongodb://127.0.0.1:27017/herb_quality");
  console.log("✅ MongoDB connected");
};

module.exports = { connectDB, SensorModel };
