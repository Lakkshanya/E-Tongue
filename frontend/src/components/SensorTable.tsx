import React from "react";

type Props = { sensors?: Record<string, any> };

export const SensorTable: React.FC<Props> = ({ sensors }) => {
  if (!sensors) return <p>No sensor data</p>;

  return (
    <div className="table-responsive-wrapper"> {/* Add this wrapper */}
      <table className="sensor-table">
        <thead>
          <tr>
            {Object.keys(sensors).map((key) => (
              <th key={key}>{key}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr>
            {Object.values(sensors).map((val, idx) => (
              <td key={idx}>{val}</td>
            ))}
          </tr>
        </tbody>
      </table>
    </div>
  );
};