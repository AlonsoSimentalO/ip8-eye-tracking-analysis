from pathlib import Path
import importlib
import pyarrow.parquet as pq
from ip8.io.tables import load_json, read_csv
from ip8.provenance.store import sha256


def native_path(value): return Path(str(value).replace('\\','/'))


class Study:
    def __init__(self, root, name):
        self.root=Path(root).resolve(); self.name=name.lower()
        if self.name not in ['ismini','tobias','rebecca']: raise ValueError('Unknown study')
        self.config_path=self.root/'configs/studies'/(self.name+'.json'); self.config=load_json(self.config_path)
        self.base=self.root/self.config['directory']; self.core=self.base/self.config['core']
        self.manifest_path=self.core/'manifest.json'; self.manifest=load_json(self.manifest_path)
        self.plugin=importlib.import_module('ip8.studies.'+self.config['adapter'])

    def recordings(self, selection=None):
        result=[self.plugin.record(self,row,i) for i,row in enumerate(sorted(self.manifest['recordings'],key=lambda r:r['recording_id']),1)]
        if selection:
            chosen=set(selection); result=[r for r in result if r.alias in chosen or r.recording_id in chosen]
            if len(result)!=len(chosen): raise ValueError('Selection does not identify unique known recordings')
        return result

    def interval_rows(self):
        return pq.read_table(self.base/self.config['intervals']).to_pylist()

    def quality_rows(self): return read_csv(self.base/self.config['quality_reference'])

    def provenance(self):
        return {'study':self.name,'configuration_sha256':sha256(self.config_path),'source_manifest_sha256':sha256(self.manifest_path),
            'source_manifest':self.manifest_path.relative_to(self.root).as_posix(), 'quality_policy':self.config['quality_policy'],
            'source_intervals_sha256':sha256(self.base/self.config['intervals']),
            'quality_reference_sha256':sha256(self.base/self.config['quality_reference'])}

    def catalog(self):
        rows=self.recordings()
        return {**self.provenance(),'recordings':len(rows),'database_valid_recordings':sum(r.database_valid for r in rows),'samples':sum(r.samples for r in rows),
            'version':self.config['version'],'design':self.config['design'],'identity_policy':self.config['identity_policy'],
            'open_semantics':self.config['raw_condition_status']}
