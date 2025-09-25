const { SerialPort } = require("serialport");
const { ReadlineParser } = require("@serialport/parser-readline");
const { SensorModel } = require("./db");
const { getPrediction } = require("./mlClient");
const { db } = require("./firebase");

let processed = false; // allow only one reading

const initSerial = () => {
  const port = new SerialPort({ path: "COM10", baudRate: 9600 });
  const parser = port.pipe(new ReadlineParser({ delimiter: "\n" }));

  parser.on("data", async (line) => {
    console.log("Raw Serial Data:", line);

    let data;
    try {
      data = JSON.parse(line);
    } catch (err) {
      console.log("❌ Invalid JSON, skipping:", line);
      return;
    }

    if (!data.sensors) {
      console.log("⚠️ No sensors object in data, skipping:", data);
      return;
    }

    if (processed) {
      console.log("⚠️ Already processed one reading, ignoring.");
      return;
    }

    try {
      processed = true;

      // Save to MongoDB
      await SensorModel.create(data);

      // Get ML prediction
      const prediction = await getPrediction(data);

      // Save to Firebase
      await db.ref("predictions").push({
        ...prediction,
        timestamp: new Date().toISOString()
      });

      console.log("✅ Processed:", prediction);
    } catch (err) {
      console.error("❌ Failed to process:", err.message);
    }
  });

  port.on("error", (err) => {
    console.error("Serial Port Error:", err.message);
  });

  console.log("✅ Serial initialized on COM10");
};

module.exports = { initSerial };
