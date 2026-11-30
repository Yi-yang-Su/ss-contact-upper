#!/usr/bin/env python3
"""Verify original historical archives in place; no download, extraction or inference."""
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import tarfile
import threading
import time
import traceback

ROOT = Path('./research')
DATA = ROOT/'data/dated_msa_20221231_v2'
OUT = ROOT/'postprocessed_20261026/turn_subtype_recovery/u3_archive_verification_20261118_v1'
ITEMS = [
 ('uniref30_2202.tar.gz',82977314638,'2c7e7de12113559a97857da01389f3c1'),
 ('colabfold_envdb_202108.tar.gz',117965643010,'fb4976e65837fb8167d46ad0e3653c9c'),
]
LOCK=threading.Lock()
STATE={}
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,obj):
    tmp=OUT/(name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    os.replace(tmp,OUT/name)
def update(name,**fields):
    with LOCK:
        STATE.setdefault(name,{}).update(fields)
        save('status.json',dict(updated_utc=utc(),pid=os.getpid(),items=STATE))

class HashingReader:
    def __init__(self,raw,name):
        self.raw,self.name=raw,name
        self.md5,self.sha256=hashlib.md5(),hashlib.sha256()
        self.bytes=0
        self.last=0
    def read(self,size=-1):
        b=self.raw.read(size)
        self.md5.update(b);self.sha256.update(b);self.bytes+=len(b)
        now=time.monotonic()
        if now-self.last>=20:
            update(self.name,compressed_bytes_read=self.bytes,heartbeat_utc=utc())
            self.last=now
        return b
    def seekable(self):
        return False

def safe_name(name):
    p=PurePosixPath(name)
    return bool(name) and not p.is_absolute() and '..' not in p.parts and '\\' not in name

def verify(item):
    name,expected_size,expected_md5=item
    source=DATA/name
    started=utc()
    start=time.monotonic()
    try:
        before=source.stat()
        assert before.st_size==expected_size,(name,before.st_size,expected_size)
        page=(DATA/'colabfold_downloads.decoded.html').read_text()
        assert expected_md5 in page,'Publisher checksum absent from retained source page'
        update(name,state='VERIFYING_GZIP_TAR_AND_HASHES',expected_bytes=expected_size,
               started_utc=started,compressed_bytes_read=0)
        members=[];seen=set();total=0
        with source.open('rb',buffering=8*1024*1024) as raw:
            reader=HashingReader(raw,name)
            with gzip.GzipFile(fileobj=reader,mode='rb') as gz:
                with tarfile.open(fileobj=gz,mode='r|',bufsize=8*1024*1024) as archive:
                    for member in archive:
                        assert safe_name(member.name),('unsafe_path',member.name)
                        normalized=posixpath.normpath(member.name)
                        assert normalized not in seen,('duplicate_path',member.name)
                        seen.add(normalized)
                        assert member.isfile() or member.isdir() or member.issym() or member.islnk(),('unsafe_type',member.name)
                        if member.issym() or member.islnk():
                            target=member.linkname
                            assert not PurePosixPath(target).is_absolute() and '\\' not in target
                            resolved=posixpath.normpath(posixpath.join(posixpath.dirname(normalized),target)) if member.issym() else posixpath.normpath(target)
                            assert resolved!='..' and not resolved.startswith('../'),('escaping_link',member.name,target)
                        total+=member.size if member.isfile() else 0
                        members.append(dict(name=member.name,type=member.type.decode('ascii'),size=member.size,linkname=member.linkname))
                        update(name,members_seen=len(members),uncompressed_file_bytes_seen=total)
                # tar end blocks can precede gzip trailer. Drain to enforce complete CRC/ISIZE.
                while gz.read(8*1024*1024):
                    pass
            assert reader.bytes==expected_size,(reader.bytes,expected_size)
            assert reader.md5.hexdigest()==expected_md5,('publisher_md5_mismatch',name)
        after=source.stat()
        assert (before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino),'archive changed during verification'
        result=dict(name=name,path=str(source),state='VERIFIED_ARCHIVE',started_utc=started,
            completed_utc=utc(),seconds=time.monotonic()-start,bytes=reader.bytes,
            md5=reader.md5.hexdigest(),publisher_md5=expected_md5,sha256=reader.sha256.hexdigest(),
            gzip_integrity=True,tar_stream_complete=True,path_safety=True,
            uncompressed_file_bytes=total,members=members,
            source_stat=dict(size=after.st_size,mtime_ns=after.st_mtime_ns,inode=after.st_ino))
        save(name+'.verification.json',result)
        update(name,state='VERIFIED_ARCHIVE',compressed_bytes_read=reader.bytes,
               sha256=result['sha256'],completed_utc=result['completed_utc'],uncompressed_file_bytes=total)
        return result
    except Exception:
        failure=dict(name=name,state='FAILED_VERIFICATION',error=traceback.format_exc(),time_utc=utc())
        save(name+'.failure.json',failure)
        update(name,**{k:v for k,v in failure.items() if k!='name'})
        return failure

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    save('launch_identity.json',dict(pid=os.getpid(),started_utc=utc(),
        proc_stat=Path('/proc/self/stat').read_text(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        expected_archives=ITEMS,workers=2,scope='Archive verification only; original downloader status retained.'))
    for source in ('download_status.json','aria2.log','download_urls.txt','colabfold_downloads.decoded.html'):
        (OUT/(source+'.input')).write_bytes((DATA/source).read_bytes())
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(verify,ITEMS))
    success=all(x['state']=='VERIFIED_ARCHIVE' for x in results)
    save('completion.json',dict(status='PASS_ARCHIVE_VERIFICATION' if success else 'FAILED_ARCHIVE_VERIFICATION',
         completed_utc=utc(),archives=[{k:v for k,v in x.items() if k!='members'} for x in results],
         no_extraction=True,no_msa_search=True,no_prediction=True))
    if not success:
        raise SystemExit(1)

if __name__=='__main__':
    main()
