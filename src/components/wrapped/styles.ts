export const STORY_CSS = `
@keyframes wfill{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes wgrow{from{transform:scaleY(0)}to{transform:scaleY(1)}}
@keyframes wdraw{to{stroke-dashoffset:0}}
@keyframes wdriftL{from{transform:translateX(0)}to{transform:translateX(-50%)}}
@keyframes wdriftR{from{transform:translateX(-50%)}to{transform:translateX(0)}}
@keyframes wrise{from{transform:translateY(40%);opacity:0}to{transform:none;opacity:1}}
@keyframes wfade{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@keyframes wconf{0%{transform:translate(0,0) rotate(0);opacity:1}100%{transform:translate(var(--dx),var(--dy)) rotate(360deg);opacity:0}}
`;
