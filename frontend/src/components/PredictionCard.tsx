type Props = {
  prediction: {
    quality_score: number;
    adulteration_detected: boolean;
  };
};

export const PredictionCard: React.FC<Props> = ({ prediction }) => {
  if (!prediction) return null; // safety check

  // Safe if NO adulteration detected
  const safe = !prediction.adulteration_detected;

  return (
    <div className={`prediction-card ${safe ? "safe" : "unsafe"}`}>
      <h2>Prediction Result</h2>
      <p><strong>Quality Score:</strong> {prediction.quality_score.toFixed(2)}</p>
      <p><strong>Status:</strong> {safe ? "Safe " : "Unsafe "}</p>
      <p><strong>Adulteration Detected:</strong> {prediction.adulteration_detected ? "Yes " : "No "}</p>
    </div>
  );
};

