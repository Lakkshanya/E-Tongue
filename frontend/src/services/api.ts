import axios from "axios";

export const fetchSensors = async () => {
  const res = await axios.get("http://localhost:4000/api/sensors");
  return res.data;
};

export const fetchPredictions = async () => {
  const res = await axios.get(
    "https://e-tongue-75e92-default-rtdb.asia-southeast1.firebasedatabase.app/predictions.json"
  );
  return res.data;
};
