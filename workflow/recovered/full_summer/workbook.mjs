import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';
const dir=path.join(process.env.STUDY_WORK_DIR,'formal');
const name=process.argv[2];
const {sheets}=JSON.parse(await fs.readFile(path.join(dir,name+'.json'),'utf8'));
const wb=Workbook.create();
for(const [title,{headers,rows}] of Object.entries(sheets)){
    const sh=wb.worksheets.add(title);
    sh.showGridLines=false;
    sh.getRangeByIndexes(0,0,1,headers.length).values=[headers];
    const head=sh.getRangeByIndexes(0,0,1,headers.length);
    head.format.fill='#E8EFF7';
    head.format.font.bold=true;
    head.format.font.color='#17365B';
    head.format.wrapText=true;
    head.format.rowHeight=29;
    for(let i=0;i<headers.length;i++){
        const wide=title==='索引'?(i===1?89:31):Math.min(30,Math.max(13,headers[i].length+3));
        sh.getRangeByIndexes(0,i,Math.max(rows.length+1,2),1).format.columnWidth=wide;
    }
    for(let i=0;i<rows.length;i+=2500){
        const chunk=rows.slice(i,i+2500);
        sh.getRangeByIndexes(i+1,0,chunk.length,headers.length).values=chunk;
    }
    if(title==='索引'){
        const r=sh.getRangeByIndexes(1,0,rows.length,headers.length);
        r.format.wrapText=true;
        r.format.rowHeight=30;
    }
    sh.freezePanes.freezeRows(1);
}
wb.recalculate();
const check=await wb.inspect({kind:'table',range:'索引!A1:B5',tableMaxRows:5,tableMaxCols:2});
console.log(check.ndjson);
const output=await SpreadsheetFile.exportXlsx(wb);
await output.save(path.join(dir,name+'-base.xlsx'));
const pic=await wb.render({sheetName:'索引',range:'A1:B9',scale:1,format:'png'});
await fs.writeFile(path.join(dir,name+'-preview.png'),new Uint8Array(await pic.arrayBuffer()));
