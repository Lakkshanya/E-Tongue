const axios = require("axios");

const getPrediction = async (data) => {
  try {
    // ✅ Correct FastAPI port (5000 instead of 8000)
    const res = await axios.post("http://127.0.0.1:5000/predict", data);
    return res.data;
  } catch (err) {
    console.error("ML API error:", err.message);
    if (err.response) {
      console.error("Response:", err.response.data);
    }
    return { quality_score: null, adulteration_detected: null };
  }
};

module.exports = { getPrediction };
