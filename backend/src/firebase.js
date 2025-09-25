const admin = require("firebase-admin");
const serviceAccount = require("../firebase-key.json"); // Firebase service account

admin.initializeApp({
  credential: admin.credential.cert(serviceAccount),
  databaseURL: "https://e-tongue-75e92-default-rtdb.asia-southeast1.firebasedatabase.app"
});

const db = admin.database();
module.exports = { db };
