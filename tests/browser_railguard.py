"""只用临时图库，实际运行 RailGuard，并验证快捷键与批量复核。"""
from pathlib import Path
from contextlib import closing
import sqlite3, json, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import browser_smoke as runner


def verify(page,url,output,root):
    page.set_default_timeout(65000)
    page.goto(url)
    page.get_by_text("样本预览").first.wait_for()
    side=page.locator('[data-testid=stSidebar]')
    def navigate(text):
        side.get_by_role("button",name=text).first.click()
    ed=page.frame_locator('iframe[title*=rail_editor]')
    el=ed.locator
    def ready(i):
        el(f'body[data-ready="{i}"]').wait_for()
        page.wait_for_timeout(280)
        assert not page.locator('[data-testid=stException]').count()
    def state(i):
        with closing(sqlite3.connect(root/'library/rail.db')) as db:
            st,boxes,pred,run=db.execute("SELECT state,boxes,pred,run FROM samples WHERE id=?",(i,)).fetchone()
        return st,json.loads(boxes),json.loads(pred),json.loads(run)
    press=page.keyboard.press
    navigate("标注审核")
    ready(1)
    el('#annotate').wait_for()

    el("#board:focus").wait_for(timeout=3000)
    press('p')
    el('#counter').filter(has_text='3 个框').wait_for()
    r=state(1)
    assert r[0]=='已预标注' and r[3]['model']=='railguard_external_416.pt'
    assert len(r[1])==3 and r[3]['conf']==.30 and r[3]['size']==416
    print("canvas inference OK",r[3],flush=True)
    el('#follow').check()
    page.wait_for_timeout(200)
    assert el('#fit').inner_text()!='100%'
    before=el('#board').evaluate("()=>boxes[0].slice()")
    edge=el('#board').evaluate("()=>edgeHandles(boxes[0])[2]")
    rect=el('#board').bounding_box()
    x,y=rect['x']+edge[0],rect['y']+edge[1]
    page.mouse.move(x,y)
    page.mouse.down()
    page.mouse.move(x-16,y,steps=5)
    page.mouse.up()
    after=el('#board').evaluate("()=>boxes[0].slice()")
    assert after[3]<before[3] and before[4]==after[4] and before[2]==after[2],(before,after)
    press('Control+z')
    assert el('#board').evaluate("()=>boxes[0].slice()")==before
    el('#railClasses button').first.click()
    assert el('#board').evaluate("()=>boxes[0][0]")==0
    press('Enter')
    ready(2)
    assert state(1)[0]=='已确认' and state(1)[1][0][0]==0 and state(1)[2]==r[2]
    assert el('#follow').is_checked()
    print('edge resize, undo, classes, Enter, raw predictions OK',flush=True)
    navigate("智能检测")
    page.get_by_text("RailGuard · 外部 YOLOv8s",exact=False).first.wait_for()
    scope=page.locator('[data-testid=stSelectbox]').filter(has_text="处理范围")
    scope.locator('[data-baseweb=select]').click()
    page.get_by_role("option",name="所有未标注").click()
    page.wait_for_timeout(400)
    page.get_by_role("button",name="推理并审核本批").click()
    ready(2)
    page.get_by_text("退出批次 · 本次预标注").wait_for()
    assert state(1)[0]=='已确认' and state(1)[1][0][0]==0
    assert all(state(i)[3].get('model')=='railguard_external_416.pt' for i in range(2,11))
    assert all(not state(i)[3] for i in range(11,21))
    print("batch OK",flush=True)
    page.set_viewport_size({"width":1366,"height":768})
    page.wait_for_timeout(850)
    page.mouse.move(0,0)
    page.locator('[data-testid="stToast"]').first.wait_for(state="hidden")
    page.screenshot(path=output/'review.png')
    area=el('#confirm').bounding_box()
    assert area['y']+area['height']<=768
    el("#board:focus").wait_for(timeout=3000)
    press("Enter")
    ready(3)
    press("Enter")
    ready(4)
    assert state(2)[0]==state(3)[0]=='已确认'
    press('Enter')
    el('#notice').filter(has_text='勾选').wait_for()
    assert state(4)[0]=='已预标注'
    press('n')
    assert el('#emptyOK').is_checked()
    press('n')
    assert not el('#emptyOK').is_checked()
    for i in range(5,10):
        press('d')
        ready(i)
    assert not state(9)[2]
    el('#preview').check()
    el('#adopt').click()
    press("Control+s")
    ready(10)
    assert state(9)[0]=='待复核' and len(state(9)[1])==1 and not state(9)[2]
    print('OK: consecutive Enter, empty guard, low-score hints, save-next',flush=True)


if __name__=='__main__':
    runner.main(check=verify, demo=False)
