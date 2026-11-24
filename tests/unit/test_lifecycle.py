from phasetrace.lifecycle import LifecycleEngine
def test_lifecycle_progression():
    l=LifecycleEngine(); assert l.phase=='PLANNING'; l.observe(1,'tool_call',True); assert l.phase=='EXECUTION'; l.observe(2,'test_run',False); assert l.phase=='VERIFICATION'; l.observe(3,'test_run',False); assert l.phase=='RECOVERY'
