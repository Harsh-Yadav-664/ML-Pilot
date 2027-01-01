import { useEffect, useRef, useState } from 'react';
import { Upload, X } from 'lucide-react';
import { describeError, uploadDataset, type DatasetInfo } from '../api';
import { useStore } from '../store';

export function UploadModal() {
  const { setUploadOpen, ingestCsv, demo } = useStore();
  const modal = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const [pending, setPending] = useState<{ file: File; info: DatasetInfo }>();
  const [target, choose] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const dialog = modal.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);

  async function take(file?: File) {
    if (!file || busy) return;
    setError('');
    if (!/\.csv$/i.test(file.name)) return setError('Choose a .csv file with a header row.');
    if (demo) return ingestCsv(file);
    setBusy(true);
    try {
      const info = await uploadDataset(file);
      if (info.columns.length < 2) return setError('Include at least one input column and one outcome column.');
      if (info.total_rows < 1) return setError('The file has a header but no data rows.');
      setPending({ file, info });
    } catch (err) {
      setError(describeError(err));
    } finally {
      setBusy(false);
    }
  }

  return <dialog className="guide import-file" aria-labelledby="import-title" ref={modal} onCancel={() => setUploadOpen(false)}>
    <button className="float-right p-2" aria-label="Close upload" onClick={() => setUploadOpen(false)}><X size={18}/></button>
    <h2 id="import-title">{pending ? 'What should the model predict?' : 'Upload a CSV'}</h2>
    {pending ? <>
      <p>{pending.info.filename} · {pending.info.total_rows.toLocaleString('en-US')} rows · {pending.info.columns.length} columns</p>
      <label>Outcome column
        <select value={target} onChange={e => choose(e.target.value)}>
          <option value="">Choose a column</option>
          {pending.info.columns.map(name => <option key={name}>{name}</option>)}
        </select>
      </label>
      <p>Choose a category such as churned (yes or no). Training uses the other columns as possible inputs. Remove any information recorded after the outcome.</p>
      <button className="primary" disabled={!target} onClick={() => void ingestCsv(pending.file, {
        data_version_id: pending.info.data_version_id, filename: pending.info.filename,
        target_column: target, short_hash: pending.info.short_hash,
      })}>Open and train baseline</button>
    </> : <>
      <p>Include column names in the first row. {demo ? 'Demo mode uses simulated statistics.' : 'Selecting a file uploads it to this project. You’ll choose a prediction target before training.'}</p>
      <button className="dropzone" disabled={busy} onDragOver={e => e.preventDefault()}
        onDrop={e => { e.preventDefault(); void take(e.dataTransfer.files[0]); }} onClick={() => input.current?.click()}>
        <Upload size={22}/>{busy ? 'Reading columns…' : 'Choose a file or drop it here'}
      </button>
      <input ref={input} type="file" hidden accept=".csv" onChange={e => { void take(e.target.files?.[0]); e.target.value = ''; }}/>
    </>}
    {error && <div className="mt-4 text-clay" role="alert">{error}</div>}
  </dialog>;
}
