import React from "react";
import "./App.css";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import DiseasePrediction from "./components/DiseasePrediction";

function App() {
  return (
    <div className="App">
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<DiseasePrediction />} />
        </Routes>
      </BrowserRouter>
    </div>
  );
}

export default App;
