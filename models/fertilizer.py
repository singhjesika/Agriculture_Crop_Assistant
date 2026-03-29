import pandas as pd
import os

class FertilizerAdvisor:
    def __init__(self):
        self.fertilizer_data = None
        self._load_data()

    def _load_data(self):
        """Load fertilizer CSV if available."""
        try:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            csv_path = os.path.join(base_dir, "data", "fertilizer.csv")
            self.fertilizer_data = pd.read_csv(csv_path)
            print(f"[FertilizerAdvisor] Loaded fertilizer data: {len(self.fertilizer_data)} records")
        except FileNotFoundError:
            print("[FertilizerAdvisor] fertilizer.csv not found. Using rule-based advisor.")
        except Exception as e:
            print(f"[FertilizerAdvisor] ERROR: {e}")

    def suggest(self, crop, nitrogen, phosphorus, potassium):
        """Suggest fertilizer based on crop and soil NPK levels."""
        crop = crop.strip().lower() if crop else "general"

        # Try CSV-based lookup first
        if self.fertilizer_data is not None:
            result = self._csv_based_suggest(crop, nitrogen, phosphorus, potassium)
            if result:
                return result

        # Fallback: rule-based
        return self._rule_based_suggest(crop, nitrogen, phosphorus, potassium)

    def _csv_based_suggest(self, crop, nitrogen, phosphorus, potassium):
        """Look up fertilizer recommendation from CSV data."""
        try:
            df = self.fertilizer_data.copy()
            df.columns = df.columns.str.lower().str.strip()

            # Filter by crop if column exists
            if "crop" in df.columns:
                match = df[df["crop"].str.lower() == crop]
                if not match.empty:
                    row = match.iloc[0]
                    suggestions = []

                    if "fertilizer" in row:
                        suggestions.append(f"Recommended: {row['fertilizer']}")
                    if "npk_ratio" in row:
                        suggestions.append(f"NPK Ratio: {row['npk_ratio']}")

                    return " | ".join(suggestions) if suggestions else None
            return None
        except Exception as e:
            print(f"[FertilizerAdvisor] CSV lookup error: {e}")
            return None

    def _rule_based_suggest(self, crop, nitrogen, phosphorus, potassium):
        """Smart rule-based fertilizer recommendation."""
        suggestions = []
        dosage_notes = []

        # Nitrogen analysis
        if nitrogen < 20:
            suggestions.append("Urea (46-0-0)")
            dosage_notes.append("Apply 50 kg/acre of Urea for nitrogen boost")
        elif nitrogen < 40:
            suggestions.append("Ammonium Sulphate (21-0-0)")
            dosage_notes.append("Apply 25 kg/acre of Ammonium Sulphate")

        # Phosphorus analysis
        if phosphorus < 15:
            suggestions.append("DAP - Di-Ammonium Phosphate (18-46-0)")
            dosage_notes.append("Apply 40 kg/acre of DAP at sowing time")
        elif phosphorus < 30:
            suggestions.append("Single Super Phosphate (0-16-0)")
            dosage_notes.append("Apply 30 kg/acre of SSP")

        # Potassium analysis
        if potassium < 15:
            suggestions.append("MOP - Muriate of Potash (0-0-60)")
            dosage_notes.append("Apply 20 kg/acre of MOP")
        elif potassium < 30:
            suggestions.append("SOP - Sulphate of Potash (0-0-50)")
            dosage_notes.append("Apply 15 kg/acre of SOP")

        # Crop-specific overrides
        crop_specific = {
            "rice": "NPK 20:20:20 — apply 3 doses: basal, tillering, panicle initiation",
            "wheat": "NPK 12:32:16 at sowing + Urea top-dressing at tillering",
            "maize": "NPK 26:13:13 at sowing + Urea split application",
            "sugarcane": "NPK 15:15:15 + additional Potash for juice quality",
            "cotton": "NPK 12:12:12 + Boron micronutrient for boll setting",
            "tomato": "NPK 19:19:19 at vegetative + 13:0:45 at fruiting stage",
            "potato": "NPK 12:32:16 at planting + Sulphate of Potash at tuber initiation",
            "soybean": "NPK 0:20:20 (low N as it fixes nitrogen) + Rhizobium seed treatment",
        }

        if crop in crop_specific:
            return f"🌾 {crop.capitalize()} specific: {crop_specific[crop]}"

        if suggestions:
            result = "Recommended Fertilizers:\n"
            result += " + ".join(suggestions) + "\n\n"
            result += "📋 Dosage Guide:\n" + "\n".join(f"• {d}" for d in dosage_notes)
            return result

        return "✅ Soil NPK levels are balanced. Apply NPK 20:20:20 as a maintenance dose."
