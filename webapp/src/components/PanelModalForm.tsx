import { useState, type ChangeEvent, type FormEvent } from "react";
import { Plus, Upload, X } from "lucide-react";

interface PanelModalFormProps {
  open: boolean;
  nextIndex: number;
  onClose: () => void;
  onRegister: (
    code: string,
    capacityKwh: number,
    rgbPhotoUrl: string | null,
    rgbPhotoName: string | null,
  ) => void;
}

export function PanelModalForm({ open, nextIndex, onClose, onRegister }: PanelModalFormProps) {
  const [code, setCode] = useState(`STR-A-P0${nextIndex}`);
  const [capacity, setCapacity] = useState(540);
  const [photoUrl, setPhotoUrl] = useState<string | null>(null);
  const [photoName, setPhotoName] = useState<string | null>(null);

  if (!open) return null;

  const handlePhoto = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setPhotoUrl(URL.createObjectURL(file));
    setPhotoName(file.name);
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!code.trim()) return;
    onRegister(code.trim().toUpperCase(), Math.max(50, capacity), photoUrl, photoName);
    setCode(`STR-A-P0${nextIndex + 1}`);
    setPhotoUrl(null);
    setPhotoName(null);
    onClose();
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Registrar nuevo panel">
      <form className="modal-card" onSubmit={handleSubmit}>
        <div className="section-head">
          <h2>Registrar nuevo panel solar</h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Cerrar">
            <X size={16} />
          </button>
        </div>

        <label className="form-field">
          <span>Código identificador del panel</span>
          <input
            type="text"
            className="text-input"
            value={code}
            onChange={(e) => setCode(e.target.value)}
            required
          />
        </label>

        <label className="form-field">
          <span>Capacidad nominal (kWh/h)</span>
          <input
            type="number"
            className="text-input"
            min={50}
            max={5000}
            value={capacity}
            onChange={(e) => setCapacity(Number(e.target.value))}
            required
          />
        </label>

        <label className="upload-slot">
          <Upload size={15} />
          <span>{photoName ? `Foto seleccionada: ${photoName}` : "Adjuntar fotografía RGB inicial (opcional)"}</span>
          <input type="file" accept="image/png,image/jpeg,image/webp" onChange={handlePhoto} />
        </label>

        <div className="btn-row modal-actions">
          <button type="button" className="btn btn-secondary" onClick={onClose}>
            Cancelar
          </button>
          <button type="submit" className="btn btn-primary">
            <Plus size={15} />
            Guardar panel
          </button>
        </div>
      </form>
    </div>
  );
}
