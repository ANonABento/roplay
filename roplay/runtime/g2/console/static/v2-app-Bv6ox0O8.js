function DE(t,e){for(var n=0;n<e.length;n++){const i=e[n];if(typeof i!="string"&&!Array.isArray(i)){for(const r in i)if(r!=="default"&&!(r in t)){const s=Object.getOwnPropertyDescriptor(i,r);s&&Object.defineProperty(t,r,s.get?s:{enumerable:!0,get:()=>i[r]})}}}return Object.freeze(Object.defineProperty(t,Symbol.toStringTag,{value:"Module"}))}(function(){const e=document.createElement("link").relList;if(e&&e.supports&&e.supports("modulepreload"))return;for(const r of document.querySelectorAll('link[rel="modulepreload"]'))i(r);new MutationObserver(r=>{for(const s of r)if(s.type==="childList")for(const o of s.addedNodes)o.tagName==="LINK"&&o.rel==="modulepreload"&&i(o)}).observe(document,{childList:!0,subtree:!0});function n(r){const s={};return r.integrity&&(s.integrity=r.integrity),r.referrerPolicy&&(s.referrerPolicy=r.referrerPolicy),r.crossOrigin==="use-credentials"?s.credentials="include":r.crossOrigin==="anonymous"?s.credentials="omit":s.credentials="same-origin",s}function i(r){if(r.ep)return;r.ep=!0;const s=n(r);fetch(r.href,s)}})();function Uh(t){return t&&t.__esModule&&Object.prototype.hasOwnProperty.call(t,"default")?t.default:t}var K_={exports:{}},du={},Z_={exports:{}},qe={};/**
 * @license React
 * react.production.min.js
 *
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */var Za=Symbol.for("react.element"),IE=Symbol.for("react.portal"),UE=Symbol.for("react.fragment"),OE=Symbol.for("react.strict_mode"),FE=Symbol.for("react.profiler"),kE=Symbol.for("react.provider"),zE=Symbol.for("react.context"),BE=Symbol.for("react.forward_ref"),HE=Symbol.for("react.suspense"),GE=Symbol.for("react.memo"),VE=Symbol.for("react.lazy"),vm=Symbol.iterator;function WE(t){return t===null||typeof t!="object"?null:(t=vm&&t[vm]||t["@@iterator"],typeof t=="function"?t:null)}var Q_={isMounted:function(){return!1},enqueueForceUpdate:function(){},enqueueReplaceState:function(){},enqueueSetState:function(){}},J_=Object.assign,e0={};function Fo(t,e,n){this.props=t,this.context=e,this.refs=e0,this.updater=n||Q_}Fo.prototype.isReactComponent={};Fo.prototype.setState=function(t,e){if(typeof t!="object"&&typeof t!="function"&&t!=null)throw Error("setState(...): takes an object of state variables to update or a function which returns an object of state variables.");this.updater.enqueueSetState(this,t,e,"setState")};Fo.prototype.forceUpdate=function(t){this.updater.enqueueForceUpdate(this,t,"forceUpdate")};function t0(){}t0.prototype=Fo.prototype;function Oh(t,e,n){this.props=t,this.context=e,this.refs=e0,this.updater=n||Q_}var Fh=Oh.prototype=new t0;Fh.constructor=Oh;J_(Fh,Fo.prototype);Fh.isPureReactComponent=!0;var _m=Array.isArray,n0=Object.prototype.hasOwnProperty,kh={current:null},i0={key:!0,ref:!0,__self:!0,__source:!0};function r0(t,e,n){var i,r={},s=null,o=null;if(e!=null)for(i in e.ref!==void 0&&(o=e.ref),e.key!==void 0&&(s=""+e.key),e)n0.call(e,i)&&!i0.hasOwnProperty(i)&&(r[i]=e[i]);var a=arguments.length-2;if(a===1)r.children=n;else if(1<a){for(var l=Array(a),c=0;c<a;c++)l[c]=arguments[c+2];r.children=l}if(t&&t.defaultProps)for(i in a=t.defaultProps,a)r[i]===void 0&&(r[i]=a[i]);return{$$typeof:Za,type:t,key:s,ref:o,props:r,_owner:kh.current}}function jE(t,e){return{$$typeof:Za,type:t.type,key:e,ref:t.ref,props:t.props,_owner:t._owner}}function zh(t){return typeof t=="object"&&t!==null&&t.$$typeof===Za}function XE(t){var e={"=":"=0",":":"=2"};return"$"+t.replace(/[=:]/g,function(n){return e[n]})}var xm=/\/+/g;function qu(t,e){return typeof t=="object"&&t!==null&&t.key!=null?XE(""+t.key):e.toString(36)}function ac(t,e,n,i,r){var s=typeof t;(s==="undefined"||s==="boolean")&&(t=null);var o=!1;if(t===null)o=!0;else switch(s){case"string":case"number":o=!0;break;case"object":switch(t.$$typeof){case Za:case IE:o=!0}}if(o)return o=t,r=r(o),t=i===""?"."+qu(o,0):i,_m(r)?(n="",t!=null&&(n=t.replace(xm,"$&/")+"/"),ac(r,e,n,"",function(c){return c})):r!=null&&(zh(r)&&(r=jE(r,n+(!r.key||o&&o.key===r.key?"":(""+r.key).replace(xm,"$&/")+"/")+t)),e.push(r)),1;if(o=0,i=i===""?".":i+":",_m(t))for(var a=0;a<t.length;a++){s=t[a];var l=i+qu(s,a);o+=ac(s,e,n,l,r)}else if(l=WE(t),typeof l=="function")for(t=l.call(t),a=0;!(s=t.next()).done;)s=s.value,l=i+qu(s,a++),o+=ac(s,e,n,l,r);else if(s==="object")throw e=String(t),Error("Objects are not valid as a React child (found: "+(e==="[object Object]"?"object with keys {"+Object.keys(t).join(", ")+"}":e)+"). If you meant to render a collection of children, use an array instead.");return o}function ul(t,e,n){if(t==null)return t;var i=[],r=0;return ac(t,i,"","",function(s){return e.call(n,s,r++)}),i}function $E(t){if(t._status===-1){var e=t._result;e=e(),e.then(function(n){(t._status===0||t._status===-1)&&(t._status=1,t._result=n)},function(n){(t._status===0||t._status===-1)&&(t._status=2,t._result=n)}),t._status===-1&&(t._status=0,t._result=e)}if(t._status===1)return t._result.default;throw t._result}var Jt={current:null},lc={transition:null},YE={ReactCurrentDispatcher:Jt,ReactCurrentBatchConfig:lc,ReactCurrentOwner:kh};function s0(){throw Error("act(...) is not supported in production builds of React.")}qe.Children={map:ul,forEach:function(t,e,n){ul(t,function(){e.apply(this,arguments)},n)},count:function(t){var e=0;return ul(t,function(){e++}),e},toArray:function(t){return ul(t,function(e){return e})||[]},only:function(t){if(!zh(t))throw Error("React.Children.only expected to receive a single React element child.");return t}};qe.Component=Fo;qe.Fragment=UE;qe.Profiler=FE;qe.PureComponent=Oh;qe.StrictMode=OE;qe.Suspense=HE;qe.__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED=YE;qe.act=s0;qe.cloneElement=function(t,e,n){if(t==null)throw Error("React.cloneElement(...): The argument must be a React element, but you passed "+t+".");var i=J_({},t.props),r=t.key,s=t.ref,o=t._owner;if(e!=null){if(e.ref!==void 0&&(s=e.ref,o=kh.current),e.key!==void 0&&(r=""+e.key),t.type&&t.type.defaultProps)var a=t.type.defaultProps;for(l in e)n0.call(e,l)&&!i0.hasOwnProperty(l)&&(i[l]=e[l]===void 0&&a!==void 0?a[l]:e[l])}var l=arguments.length-2;if(l===1)i.children=n;else if(1<l){a=Array(l);for(var c=0;c<l;c++)a[c]=arguments[c+2];i.children=a}return{$$typeof:Za,type:t.type,key:r,ref:s,props:i,_owner:o}};qe.createContext=function(t){return t={$$typeof:zE,_currentValue:t,_currentValue2:t,_threadCount:0,Provider:null,Consumer:null,_defaultValue:null,_globalName:null},t.Provider={$$typeof:kE,_context:t},t.Consumer=t};qe.createElement=r0;qe.createFactory=function(t){var e=r0.bind(null,t);return e.type=t,e};qe.createRef=function(){return{current:null}};qe.forwardRef=function(t){return{$$typeof:BE,render:t}};qe.isValidElement=zh;qe.lazy=function(t){return{$$typeof:VE,_payload:{_status:-1,_result:t},_init:$E}};qe.memo=function(t,e){return{$$typeof:GE,type:t,compare:e===void 0?null:e}};qe.startTransition=function(t){var e=lc.transition;lc.transition={};try{t()}finally{lc.transition=e}};qe.unstable_act=s0;qe.useCallback=function(t,e){return Jt.current.useCallback(t,e)};qe.useContext=function(t){return Jt.current.useContext(t)};qe.useDebugValue=function(){};qe.useDeferredValue=function(t){return Jt.current.useDeferredValue(t)};qe.useEffect=function(t,e){return Jt.current.useEffect(t,e)};qe.useId=function(){return Jt.current.useId()};qe.useImperativeHandle=function(t,e,n){return Jt.current.useImperativeHandle(t,e,n)};qe.useInsertionEffect=function(t,e){return Jt.current.useInsertionEffect(t,e)};qe.useLayoutEffect=function(t,e){return Jt.current.useLayoutEffect(t,e)};qe.useMemo=function(t,e){return Jt.current.useMemo(t,e)};qe.useReducer=function(t,e,n){return Jt.current.useReducer(t,e,n)};qe.useRef=function(t){return Jt.current.useRef(t)};qe.useState=function(t){return Jt.current.useState(t)};qe.useSyncExternalStore=function(t,e,n){return Jt.current.useSyncExternalStore(t,e,n)};qe.useTransition=function(){return Jt.current.useTransition()};qe.version="18.3.1";Z_.exports=qe;var I=Z_.exports;const Bh=Uh(I),Hh=DE({__proto__:null,default:Bh},[I]);/**
 * @license React
 * react-jsx-runtime.production.min.js
 *
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */var qE=I,KE=Symbol.for("react.element"),ZE=Symbol.for("react.fragment"),QE=Object.prototype.hasOwnProperty,JE=qE.__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED.ReactCurrentOwner,eM={key:!0,ref:!0,__self:!0,__source:!0};function o0(t,e,n){var i,r={},s=null,o=null;n!==void 0&&(s=""+n),e.key!==void 0&&(s=""+e.key),e.ref!==void 0&&(o=e.ref);for(i in e)QE.call(e,i)&&!eM.hasOwnProperty(i)&&(r[i]=e[i]);if(t&&t.defaultProps)for(i in e=t.defaultProps,e)r[i]===void 0&&(r[i]=e[i]);return{$$typeof:KE,type:t,key:s,ref:o,props:r,_owner:JE.current}}du.Fragment=ZE;du.jsx=o0;du.jsxs=o0;K_.exports=du;var C=K_.exports,a0={exports:{}},wn={},l0={exports:{}},c0={};/**
 * @license React
 * scheduler.production.min.js
 *
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */(function(t){function e(N,z){var W=N.length;N.push(z);e:for(;0<W;){var ee=W-1>>>1,ne=N[ee];if(0<r(ne,z))N[ee]=z,N[W]=ne,W=ee;else break e}}function n(N){return N.length===0?null:N[0]}function i(N){if(N.length===0)return null;var z=N[0],W=N.pop();if(W!==z){N[0]=W;e:for(var ee=0,ne=N.length,O=ne>>>1;ee<O;){var X=2*(ee+1)-1,J=N[X],ie=X+1,te=N[ie];if(0>r(J,W))ie<ne&&0>r(te,J)?(N[ee]=te,N[ie]=W,ee=ie):(N[ee]=J,N[X]=W,ee=X);else if(ie<ne&&0>r(te,W))N[ee]=te,N[ie]=W,ee=ie;else break e}}return z}function r(N,z){var W=N.sortIndex-z.sortIndex;return W!==0?W:N.id-z.id}if(typeof performance=="object"&&typeof performance.now=="function"){var s=performance;t.unstable_now=function(){return s.now()}}else{var o=Date,a=o.now();t.unstable_now=function(){return o.now()-a}}var l=[],c=[],f=1,h=null,u=3,p=!1,v=!1,g=!1,m=typeof setTimeout=="function"?setTimeout:null,d=typeof clearTimeout=="function"?clearTimeout:null,x=typeof setImmediate<"u"?setImmediate:null;typeof navigator<"u"&&navigator.scheduling!==void 0&&navigator.scheduling.isInputPending!==void 0&&navigator.scheduling.isInputPending.bind(navigator.scheduling);function _(N){for(var z=n(c);z!==null;){if(z.callback===null)i(c);else if(z.startTime<=N)i(c),z.sortIndex=z.expirationTime,e(l,z);else break;z=n(c)}}function S(N){if(g=!1,_(N),!v)if(n(l)!==null)v=!0,V(A);else{var z=n(c);z!==null&&Z(S,z.startTime-N)}}function A(N,z){v=!1,g&&(g=!1,d(D),D=-1),p=!0;var W=u;try{for(_(z),h=n(l);h!==null&&(!(h.expirationTime>z)||N&&!H());){var ee=h.callback;if(typeof ee=="function"){h.callback=null,u=h.priorityLevel;var ne=ee(h.expirationTime<=z);z=t.unstable_now(),typeof ne=="function"?h.callback=ne:h===n(l)&&i(l),_(z)}else i(l);h=n(l)}if(h!==null)var O=!0;else{var X=n(c);X!==null&&Z(S,X.startTime-z),O=!1}return O}finally{h=null,u=W,p=!1}}var E=!1,y=null,D=-1,M=5,T=-1;function H(){return!(t.unstable_now()-T<M)}function F(){if(y!==null){var N=t.unstable_now();T=N;var z=!0;try{z=y(!0,N)}finally{z?Q():(E=!1,y=null)}}else E=!1}var Q;if(typeof x=="function")Q=function(){x(F)};else if(typeof MessageChannel<"u"){var L=new MessageChannel,k=L.port2;L.port1.onmessage=F,Q=function(){k.postMessage(null)}}else Q=function(){m(F,0)};function V(N){y=N,E||(E=!0,Q())}function Z(N,z){D=m(function(){N(t.unstable_now())},z)}t.unstable_IdlePriority=5,t.unstable_ImmediatePriority=1,t.unstable_LowPriority=4,t.unstable_NormalPriority=3,t.unstable_Profiling=null,t.unstable_UserBlockingPriority=2,t.unstable_cancelCallback=function(N){N.callback=null},t.unstable_continueExecution=function(){v||p||(v=!0,V(A))},t.unstable_forceFrameRate=function(N){0>N||125<N?console.error("forceFrameRate takes a positive int between 0 and 125, forcing frame rates higher than 125 fps is not supported"):M=0<N?Math.floor(1e3/N):5},t.unstable_getCurrentPriorityLevel=function(){return u},t.unstable_getFirstCallbackNode=function(){return n(l)},t.unstable_next=function(N){switch(u){case 1:case 2:case 3:var z=3;break;default:z=u}var W=u;u=z;try{return N()}finally{u=W}},t.unstable_pauseExecution=function(){},t.unstable_requestPaint=function(){},t.unstable_runWithPriority=function(N,z){switch(N){case 1:case 2:case 3:case 4:case 5:break;default:N=3}var W=u;u=N;try{return z()}finally{u=W}},t.unstable_scheduleCallback=function(N,z,W){var ee=t.unstable_now();switch(typeof W=="object"&&W!==null?(W=W.delay,W=typeof W=="number"&&0<W?ee+W:ee):W=ee,N){case 1:var ne=-1;break;case 2:ne=250;break;case 5:ne=1073741823;break;case 4:ne=1e4;break;default:ne=5e3}return ne=W+ne,N={id:f++,callback:z,priorityLevel:N,startTime:W,expirationTime:ne,sortIndex:-1},W>ee?(N.sortIndex=W,e(c,N),n(l)===null&&N===n(c)&&(g?(d(D),D=-1):g=!0,Z(S,W-ee))):(N.sortIndex=ne,e(l,N),v||p||(v=!0,V(A))),N},t.unstable_shouldYield=H,t.unstable_wrapCallback=function(N){var z=u;return function(){var W=u;u=z;try{return N.apply(this,arguments)}finally{u=W}}}})(c0);l0.exports=c0;var tM=l0.exports;/**
 * @license React
 * react-dom.production.min.js
 *
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */var nM=I,Mn=tM;function ce(t){for(var e="https://reactjs.org/docs/error-decoder.html?invariant="+t,n=1;n<arguments.length;n++)e+="&args[]="+encodeURIComponent(arguments[n]);return"Minified React error #"+t+"; visit "+e+" for the full message or use the non-minified dev environment for full errors and additional helpful warnings."}var u0=new Set,ba={};function ys(t,e){Mo(t,e),Mo(t+"Capture",e)}function Mo(t,e){for(ba[t]=e,t=0;t<e.length;t++)u0.add(e[t])}var Ui=!(typeof window>"u"||typeof window.document>"u"||typeof window.document.createElement>"u"),Ed=Object.prototype.hasOwnProperty,iM=/^[:A-Z_a-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u02FF\u0370-\u037D\u037F-\u1FFF\u200C-\u200D\u2070-\u218F\u2C00-\u2FEF\u3001-\uD7FF\uF900-\uFDCF\uFDF0-\uFFFD][:A-Z_a-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u02FF\u0370-\u037D\u037F-\u1FFF\u200C-\u200D\u2070-\u218F\u2C00-\u2FEF\u3001-\uD7FF\uF900-\uFDCF\uFDF0-\uFFFD\-.0-9\u00B7\u0300-\u036F\u203F-\u2040]*$/,ym={},Sm={};function rM(t){return Ed.call(Sm,t)?!0:Ed.call(ym,t)?!1:iM.test(t)?Sm[t]=!0:(ym[t]=!0,!1)}function sM(t,e,n,i){if(n!==null&&n.type===0)return!1;switch(typeof e){case"function":case"symbol":return!0;case"boolean":return i?!1:n!==null?!n.acceptsBooleans:(t=t.toLowerCase().slice(0,5),t!=="data-"&&t!=="aria-");default:return!1}}function oM(t,e,n,i){if(e===null||typeof e>"u"||sM(t,e,n,i))return!0;if(i)return!1;if(n!==null)switch(n.type){case 3:return!e;case 4:return e===!1;case 5:return isNaN(e);case 6:return isNaN(e)||1>e}return!1}function en(t,e,n,i,r,s,o){this.acceptsBooleans=e===2||e===3||e===4,this.attributeName=i,this.attributeNamespace=r,this.mustUseProperty=n,this.propertyName=t,this.type=e,this.sanitizeURL=s,this.removeEmptyString=o}var kt={};"children dangerouslySetInnerHTML defaultValue defaultChecked innerHTML suppressContentEditableWarning suppressHydrationWarning style".split(" ").forEach(function(t){kt[t]=new en(t,0,!1,t,null,!1,!1)});[["acceptCharset","accept-charset"],["className","class"],["htmlFor","for"],["httpEquiv","http-equiv"]].forEach(function(t){var e=t[0];kt[e]=new en(e,1,!1,t[1],null,!1,!1)});["contentEditable","draggable","spellCheck","value"].forEach(function(t){kt[t]=new en(t,2,!1,t.toLowerCase(),null,!1,!1)});["autoReverse","externalResourcesRequired","focusable","preserveAlpha"].forEach(function(t){kt[t]=new en(t,2,!1,t,null,!1,!1)});"allowFullScreen async autoFocus autoPlay controls default defer disabled disablePictureInPicture disableRemotePlayback formNoValidate hidden loop noModule noValidate open playsInline readOnly required reversed scoped seamless itemScope".split(" ").forEach(function(t){kt[t]=new en(t,3,!1,t.toLowerCase(),null,!1,!1)});["checked","multiple","muted","selected"].forEach(function(t){kt[t]=new en(t,3,!0,t,null,!1,!1)});["capture","download"].forEach(function(t){kt[t]=new en(t,4,!1,t,null,!1,!1)});["cols","rows","size","span"].forEach(function(t){kt[t]=new en(t,6,!1,t,null,!1,!1)});["rowSpan","start"].forEach(function(t){kt[t]=new en(t,5,!1,t.toLowerCase(),null,!1,!1)});var Gh=/[\-:]([a-z])/g;function Vh(t){return t[1].toUpperCase()}"accent-height alignment-baseline arabic-form baseline-shift cap-height clip-path clip-rule color-interpolation color-interpolation-filters color-profile color-rendering dominant-baseline enable-background fill-opacity fill-rule flood-color flood-opacity font-family font-size font-size-adjust font-stretch font-style font-variant font-weight glyph-name glyph-orientation-horizontal glyph-orientation-vertical horiz-adv-x horiz-origin-x image-rendering letter-spacing lighting-color marker-end marker-mid marker-start overline-position overline-thickness paint-order panose-1 pointer-events rendering-intent shape-rendering stop-color stop-opacity strikethrough-position strikethrough-thickness stroke-dasharray stroke-dashoffset stroke-linecap stroke-linejoin stroke-miterlimit stroke-opacity stroke-width text-anchor text-decoration text-rendering underline-position underline-thickness unicode-bidi unicode-range units-per-em v-alphabetic v-hanging v-ideographic v-mathematical vector-effect vert-adv-y vert-origin-x vert-origin-y word-spacing writing-mode xmlns:xlink x-height".split(" ").forEach(function(t){var e=t.replace(Gh,Vh);kt[e]=new en(e,1,!1,t,null,!1,!1)});"xlink:actuate xlink:arcrole xlink:role xlink:show xlink:title xlink:type".split(" ").forEach(function(t){var e=t.replace(Gh,Vh);kt[e]=new en(e,1,!1,t,"http://www.w3.org/1999/xlink",!1,!1)});["xml:base","xml:lang","xml:space"].forEach(function(t){var e=t.replace(Gh,Vh);kt[e]=new en(e,1,!1,t,"http://www.w3.org/XML/1998/namespace",!1,!1)});["tabIndex","crossOrigin"].forEach(function(t){kt[t]=new en(t,1,!1,t.toLowerCase(),null,!1,!1)});kt.xlinkHref=new en("xlinkHref",1,!1,"xlink:href","http://www.w3.org/1999/xlink",!0,!1);["src","href","action","formAction"].forEach(function(t){kt[t]=new en(t,1,!1,t.toLowerCase(),null,!0,!0)});function Wh(t,e,n,i){var r=kt.hasOwnProperty(e)?kt[e]:null;(r!==null?r.type!==0:i||!(2<e.length)||e[0]!=="o"&&e[0]!=="O"||e[1]!=="n"&&e[1]!=="N")&&(oM(e,n,r,i)&&(n=null),i||r===null?rM(e)&&(n===null?t.removeAttribute(e):t.setAttribute(e,""+n)):r.mustUseProperty?t[r.propertyName]=n===null?r.type===3?!1:"":n:(e=r.attributeName,i=r.attributeNamespace,n===null?t.removeAttribute(e):(r=r.type,n=r===3||r===4&&n===!0?"":""+n,i?t.setAttributeNS(i,e,n):t.setAttribute(e,n))))}var Hi=nM.__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED,fl=Symbol.for("react.element"),qs=Symbol.for("react.portal"),Ks=Symbol.for("react.fragment"),jh=Symbol.for("react.strict_mode"),Md=Symbol.for("react.profiler"),f0=Symbol.for("react.provider"),d0=Symbol.for("react.context"),Xh=Symbol.for("react.forward_ref"),wd=Symbol.for("react.suspense"),Td=Symbol.for("react.suspense_list"),$h=Symbol.for("react.memo"),Ji=Symbol.for("react.lazy"),h0=Symbol.for("react.offscreen"),Em=Symbol.iterator;function jo(t){return t===null||typeof t!="object"?null:(t=Em&&t[Em]||t["@@iterator"],typeof t=="function"?t:null)}var gt=Object.assign,Ku;function ca(t){if(Ku===void 0)try{throw Error()}catch(n){var e=n.stack.trim().match(/\n( *(at )?)/);Ku=e&&e[1]||""}return`
`+Ku+t}var Zu=!1;function Qu(t,e){if(!t||Zu)return"";Zu=!0;var n=Error.prepareStackTrace;Error.prepareStackTrace=void 0;try{if(e)if(e=function(){throw Error()},Object.defineProperty(e.prototype,"props",{set:function(){throw Error()}}),typeof Reflect=="object"&&Reflect.construct){try{Reflect.construct(e,[])}catch(c){var i=c}Reflect.construct(t,[],e)}else{try{e.call()}catch(c){i=c}t.call(e.prototype)}else{try{throw Error()}catch(c){i=c}t()}}catch(c){if(c&&i&&typeof c.stack=="string"){for(var r=c.stack.split(`
`),s=i.stack.split(`
`),o=r.length-1,a=s.length-1;1<=o&&0<=a&&r[o]!==s[a];)a--;for(;1<=o&&0<=a;o--,a--)if(r[o]!==s[a]){if(o!==1||a!==1)do if(o--,a--,0>a||r[o]!==s[a]){var l=`
`+r[o].replace(" at new "," at ");return t.displayName&&l.includes("<anonymous>")&&(l=l.replace("<anonymous>",t.displayName)),l}while(1<=o&&0<=a);break}}}finally{Zu=!1,Error.prepareStackTrace=n}return(t=t?t.displayName||t.name:"")?ca(t):""}function aM(t){switch(t.tag){case 5:return ca(t.type);case 16:return ca("Lazy");case 13:return ca("Suspense");case 19:return ca("SuspenseList");case 0:case 2:case 15:return t=Qu(t.type,!1),t;case 11:return t=Qu(t.type.render,!1),t;case 1:return t=Qu(t.type,!0),t;default:return""}}function Ad(t){if(t==null)return null;if(typeof t=="function")return t.displayName||t.name||null;if(typeof t=="string")return t;switch(t){case Ks:return"Fragment";case qs:return"Portal";case Md:return"Profiler";case jh:return"StrictMode";case wd:return"Suspense";case Td:return"SuspenseList"}if(typeof t=="object")switch(t.$$typeof){case d0:return(t.displayName||"Context")+".Consumer";case f0:return(t._context.displayName||"Context")+".Provider";case Xh:var e=t.render;return t=t.displayName,t||(t=e.displayName||e.name||"",t=t!==""?"ForwardRef("+t+")":"ForwardRef"),t;case $h:return e=t.displayName||null,e!==null?e:Ad(t.type)||"Memo";case Ji:e=t._payload,t=t._init;try{return Ad(t(e))}catch{}}return null}function lM(t){var e=t.type;switch(t.tag){case 24:return"Cache";case 9:return(e.displayName||"Context")+".Consumer";case 10:return(e._context.displayName||"Context")+".Provider";case 18:return"DehydratedFragment";case 11:return t=e.render,t=t.displayName||t.name||"",e.displayName||(t!==""?"ForwardRef("+t+")":"ForwardRef");case 7:return"Fragment";case 5:return e;case 4:return"Portal";case 3:return"Root";case 6:return"Text";case 16:return Ad(e);case 8:return e===jh?"StrictMode":"Mode";case 22:return"Offscreen";case 12:return"Profiler";case 21:return"Scope";case 13:return"Suspense";case 19:return"SuspenseList";case 25:return"TracingMarker";case 1:case 0:case 17:case 2:case 14:case 15:if(typeof e=="function")return e.displayName||e.name||null;if(typeof e=="string")return e}return null}function Mr(t){switch(typeof t){case"boolean":case"number":case"string":case"undefined":return t;case"object":return t;default:return""}}function p0(t){var e=t.type;return(t=t.nodeName)&&t.toLowerCase()==="input"&&(e==="checkbox"||e==="radio")}function cM(t){var e=p0(t)?"checked":"value",n=Object.getOwnPropertyDescriptor(t.constructor.prototype,e),i=""+t[e];if(!t.hasOwnProperty(e)&&typeof n<"u"&&typeof n.get=="function"&&typeof n.set=="function"){var r=n.get,s=n.set;return Object.defineProperty(t,e,{configurable:!0,get:function(){return r.call(this)},set:function(o){i=""+o,s.call(this,o)}}),Object.defineProperty(t,e,{enumerable:n.enumerable}),{getValue:function(){return i},setValue:function(o){i=""+o},stopTracking:function(){t._valueTracker=null,delete t[e]}}}}function dl(t){t._valueTracker||(t._valueTracker=cM(t))}function m0(t){if(!t)return!1;var e=t._valueTracker;if(!e)return!0;var n=e.getValue(),i="";return t&&(i=p0(t)?t.checked?"true":"false":t.value),t=i,t!==n?(e.setValue(t),!0):!1}function Tc(t){if(t=t||(typeof document<"u"?document:void 0),typeof t>"u")return null;try{return t.activeElement||t.body}catch{return t.body}}function bd(t,e){var n=e.checked;return gt({},e,{defaultChecked:void 0,defaultValue:void 0,value:void 0,checked:n??t._wrapperState.initialChecked})}function Mm(t,e){var n=e.defaultValue==null?"":e.defaultValue,i=e.checked!=null?e.checked:e.defaultChecked;n=Mr(e.value!=null?e.value:n),t._wrapperState={initialChecked:i,initialValue:n,controlled:e.type==="checkbox"||e.type==="radio"?e.checked!=null:e.value!=null}}function g0(t,e){e=e.checked,e!=null&&Wh(t,"checked",e,!1)}function Cd(t,e){g0(t,e);var n=Mr(e.value),i=e.type;if(n!=null)i==="number"?(n===0&&t.value===""||t.value!=n)&&(t.value=""+n):t.value!==""+n&&(t.value=""+n);else if(i==="submit"||i==="reset"){t.removeAttribute("value");return}e.hasOwnProperty("value")?Rd(t,e.type,n):e.hasOwnProperty("defaultValue")&&Rd(t,e.type,Mr(e.defaultValue)),e.checked==null&&e.defaultChecked!=null&&(t.defaultChecked=!!e.defaultChecked)}function wm(t,e,n){if(e.hasOwnProperty("value")||e.hasOwnProperty("defaultValue")){var i=e.type;if(!(i!=="submit"&&i!=="reset"||e.value!==void 0&&e.value!==null))return;e=""+t._wrapperState.initialValue,n||e===t.value||(t.value=e),t.defaultValue=e}n=t.name,n!==""&&(t.name=""),t.defaultChecked=!!t._wrapperState.initialChecked,n!==""&&(t.name=n)}function Rd(t,e,n){(e!=="number"||Tc(t.ownerDocument)!==t)&&(n==null?t.defaultValue=""+t._wrapperState.initialValue:t.defaultValue!==""+n&&(t.defaultValue=""+n))}var ua=Array.isArray;function uo(t,e,n,i){if(t=t.options,e){e={};for(var r=0;r<n.length;r++)e["$"+n[r]]=!0;for(n=0;n<t.length;n++)r=e.hasOwnProperty("$"+t[n].value),t[n].selected!==r&&(t[n].selected=r),r&&i&&(t[n].defaultSelected=!0)}else{for(n=""+Mr(n),e=null,r=0;r<t.length;r++){if(t[r].value===n){t[r].selected=!0,i&&(t[r].defaultSelected=!0);return}e!==null||t[r].disabled||(e=t[r])}e!==null&&(e.selected=!0)}}function Pd(t,e){if(e.dangerouslySetInnerHTML!=null)throw Error(ce(91));return gt({},e,{value:void 0,defaultValue:void 0,children:""+t._wrapperState.initialValue})}function Tm(t,e){var n=e.value;if(n==null){if(n=e.children,e=e.defaultValue,n!=null){if(e!=null)throw Error(ce(92));if(ua(n)){if(1<n.length)throw Error(ce(93));n=n[0]}e=n}e==null&&(e=""),n=e}t._wrapperState={initialValue:Mr(n)}}function v0(t,e){var n=Mr(e.value),i=Mr(e.defaultValue);n!=null&&(n=""+n,n!==t.value&&(t.value=n),e.defaultValue==null&&t.defaultValue!==n&&(t.defaultValue=n)),i!=null&&(t.defaultValue=""+i)}function Am(t){var e=t.textContent;e===t._wrapperState.initialValue&&e!==""&&e!==null&&(t.value=e)}function _0(t){switch(t){case"svg":return"http://www.w3.org/2000/svg";case"math":return"http://www.w3.org/1998/Math/MathML";default:return"http://www.w3.org/1999/xhtml"}}function Ld(t,e){return t==null||t==="http://www.w3.org/1999/xhtml"?_0(e):t==="http://www.w3.org/2000/svg"&&e==="foreignObject"?"http://www.w3.org/1999/xhtml":t}var hl,x0=function(t){return typeof MSApp<"u"&&MSApp.execUnsafeLocalFunction?function(e,n,i,r){MSApp.execUnsafeLocalFunction(function(){return t(e,n,i,r)})}:t}(function(t,e){if(t.namespaceURI!=="http://www.w3.org/2000/svg"||"innerHTML"in t)t.innerHTML=e;else{for(hl=hl||document.createElement("div"),hl.innerHTML="<svg>"+e.valueOf().toString()+"</svg>",e=hl.firstChild;t.firstChild;)t.removeChild(t.firstChild);for(;e.firstChild;)t.appendChild(e.firstChild)}});function Ca(t,e){if(e){var n=t.firstChild;if(n&&n===t.lastChild&&n.nodeType===3){n.nodeValue=e;return}}t.textContent=e}var ga={animationIterationCount:!0,aspectRatio:!0,borderImageOutset:!0,borderImageSlice:!0,borderImageWidth:!0,boxFlex:!0,boxFlexGroup:!0,boxOrdinalGroup:!0,columnCount:!0,columns:!0,flex:!0,flexGrow:!0,flexPositive:!0,flexShrink:!0,flexNegative:!0,flexOrder:!0,gridArea:!0,gridRow:!0,gridRowEnd:!0,gridRowSpan:!0,gridRowStart:!0,gridColumn:!0,gridColumnEnd:!0,gridColumnSpan:!0,gridColumnStart:!0,fontWeight:!0,lineClamp:!0,lineHeight:!0,opacity:!0,order:!0,orphans:!0,tabSize:!0,widows:!0,zIndex:!0,zoom:!0,fillOpacity:!0,floodOpacity:!0,stopOpacity:!0,strokeDasharray:!0,strokeDashoffset:!0,strokeMiterlimit:!0,strokeOpacity:!0,strokeWidth:!0},uM=["Webkit","ms","Moz","O"];Object.keys(ga).forEach(function(t){uM.forEach(function(e){e=e+t.charAt(0).toUpperCase()+t.substring(1),ga[e]=ga[t]})});function y0(t,e,n){return e==null||typeof e=="boolean"||e===""?"":n||typeof e!="number"||e===0||ga.hasOwnProperty(t)&&ga[t]?(""+e).trim():e+"px"}function S0(t,e){t=t.style;for(var n in e)if(e.hasOwnProperty(n)){var i=n.indexOf("--")===0,r=y0(n,e[n],i);n==="float"&&(n="cssFloat"),i?t.setProperty(n,r):t[n]=r}}var fM=gt({menuitem:!0},{area:!0,base:!0,br:!0,col:!0,embed:!0,hr:!0,img:!0,input:!0,keygen:!0,link:!0,meta:!0,param:!0,source:!0,track:!0,wbr:!0});function Nd(t,e){if(e){if(fM[t]&&(e.children!=null||e.dangerouslySetInnerHTML!=null))throw Error(ce(137,t));if(e.dangerouslySetInnerHTML!=null){if(e.children!=null)throw Error(ce(60));if(typeof e.dangerouslySetInnerHTML!="object"||!("__html"in e.dangerouslySetInnerHTML))throw Error(ce(61))}if(e.style!=null&&typeof e.style!="object")throw Error(ce(62))}}function Dd(t,e){if(t.indexOf("-")===-1)return typeof e.is=="string";switch(t){case"annotation-xml":case"color-profile":case"font-face":case"font-face-src":case"font-face-uri":case"font-face-format":case"font-face-name":case"missing-glyph":return!1;default:return!0}}var Id=null;function Yh(t){return t=t.target||t.srcElement||window,t.correspondingUseElement&&(t=t.correspondingUseElement),t.nodeType===3?t.parentNode:t}var Ud=null,fo=null,ho=null;function bm(t){if(t=el(t)){if(typeof Ud!="function")throw Error(ce(280));var e=t.stateNode;e&&(e=vu(e),Ud(t.stateNode,t.type,e))}}function E0(t){fo?ho?ho.push(t):ho=[t]:fo=t}function M0(){if(fo){var t=fo,e=ho;if(ho=fo=null,bm(t),e)for(t=0;t<e.length;t++)bm(e[t])}}function w0(t,e){return t(e)}function T0(){}var Ju=!1;function A0(t,e,n){if(Ju)return t(e,n);Ju=!0;try{return w0(t,e,n)}finally{Ju=!1,(fo!==null||ho!==null)&&(T0(),M0())}}function Ra(t,e){var n=t.stateNode;if(n===null)return null;var i=vu(n);if(i===null)return null;n=i[e];e:switch(e){case"onClick":case"onClickCapture":case"onDoubleClick":case"onDoubleClickCapture":case"onMouseDown":case"onMouseDownCapture":case"onMouseMove":case"onMouseMoveCapture":case"onMouseUp":case"onMouseUpCapture":case"onMouseEnter":(i=!i.disabled)||(t=t.type,i=!(t==="button"||t==="input"||t==="select"||t==="textarea")),t=!i;break e;default:t=!1}if(t)return null;if(n&&typeof n!="function")throw Error(ce(231,e,typeof n));return n}var Od=!1;if(Ui)try{var Xo={};Object.defineProperty(Xo,"passive",{get:function(){Od=!0}}),window.addEventListener("test",Xo,Xo),window.removeEventListener("test",Xo,Xo)}catch{Od=!1}function dM(t,e,n,i,r,s,o,a,l){var c=Array.prototype.slice.call(arguments,3);try{e.apply(n,c)}catch(f){this.onError(f)}}var va=!1,Ac=null,bc=!1,Fd=null,hM={onError:function(t){va=!0,Ac=t}};function pM(t,e,n,i,r,s,o,a,l){va=!1,Ac=null,dM.apply(hM,arguments)}function mM(t,e,n,i,r,s,o,a,l){if(pM.apply(this,arguments),va){if(va){var c=Ac;va=!1,Ac=null}else throw Error(ce(198));bc||(bc=!0,Fd=c)}}function Ss(t){var e=t,n=t;if(t.alternate)for(;e.return;)e=e.return;else{t=e;do e=t,e.flags&4098&&(n=e.return),t=e.return;while(t)}return e.tag===3?n:null}function b0(t){if(t.tag===13){var e=t.memoizedState;if(e===null&&(t=t.alternate,t!==null&&(e=t.memoizedState)),e!==null)return e.dehydrated}return null}function Cm(t){if(Ss(t)!==t)throw Error(ce(188))}function gM(t){var e=t.alternate;if(!e){if(e=Ss(t),e===null)throw Error(ce(188));return e!==t?null:t}for(var n=t,i=e;;){var r=n.return;if(r===null)break;var s=r.alternate;if(s===null){if(i=r.return,i!==null){n=i;continue}break}if(r.child===s.child){for(s=r.child;s;){if(s===n)return Cm(r),t;if(s===i)return Cm(r),e;s=s.sibling}throw Error(ce(188))}if(n.return!==i.return)n=r,i=s;else{for(var o=!1,a=r.child;a;){if(a===n){o=!0,n=r,i=s;break}if(a===i){o=!0,i=r,n=s;break}a=a.sibling}if(!o){for(a=s.child;a;){if(a===n){o=!0,n=s,i=r;break}if(a===i){o=!0,i=s,n=r;break}a=a.sibling}if(!o)throw Error(ce(189))}}if(n.alternate!==i)throw Error(ce(190))}if(n.tag!==3)throw Error(ce(188));return n.stateNode.current===n?t:e}function C0(t){return t=gM(t),t!==null?R0(t):null}function R0(t){if(t.tag===5||t.tag===6)return t;for(t=t.child;t!==null;){var e=R0(t);if(e!==null)return e;t=t.sibling}return null}var P0=Mn.unstable_scheduleCallback,Rm=Mn.unstable_cancelCallback,vM=Mn.unstable_shouldYield,_M=Mn.unstable_requestPaint,yt=Mn.unstable_now,xM=Mn.unstable_getCurrentPriorityLevel,qh=Mn.unstable_ImmediatePriority,L0=Mn.unstable_UserBlockingPriority,Cc=Mn.unstable_NormalPriority,yM=Mn.unstable_LowPriority,N0=Mn.unstable_IdlePriority,hu=null,ui=null;function SM(t){if(ui&&typeof ui.onCommitFiberRoot=="function")try{ui.onCommitFiberRoot(hu,t,void 0,(t.current.flags&128)===128)}catch{}}var Yn=Math.clz32?Math.clz32:wM,EM=Math.log,MM=Math.LN2;function wM(t){return t>>>=0,t===0?32:31-(EM(t)/MM|0)|0}var pl=64,ml=4194304;function fa(t){switch(t&-t){case 1:return 1;case 2:return 2;case 4:return 4;case 8:return 8;case 16:return 16;case 32:return 32;case 64:case 128:case 256:case 512:case 1024:case 2048:case 4096:case 8192:case 16384:case 32768:case 65536:case 131072:case 262144:case 524288:case 1048576:case 2097152:return t&4194240;case 4194304:case 8388608:case 16777216:case 33554432:case 67108864:return t&130023424;case 134217728:return 134217728;case 268435456:return 268435456;case 536870912:return 536870912;case 1073741824:return 1073741824;default:return t}}function Rc(t,e){var n=t.pendingLanes;if(n===0)return 0;var i=0,r=t.suspendedLanes,s=t.pingedLanes,o=n&268435455;if(o!==0){var a=o&~r;a!==0?i=fa(a):(s&=o,s!==0&&(i=fa(s)))}else o=n&~r,o!==0?i=fa(o):s!==0&&(i=fa(s));if(i===0)return 0;if(e!==0&&e!==i&&!(e&r)&&(r=i&-i,s=e&-e,r>=s||r===16&&(s&4194240)!==0))return e;if(i&4&&(i|=n&16),e=t.entangledLanes,e!==0)for(t=t.entanglements,e&=i;0<e;)n=31-Yn(e),r=1<<n,i|=t[n],e&=~r;return i}function TM(t,e){switch(t){case 1:case 2:case 4:return e+250;case 8:case 16:case 32:case 64:case 128:case 256:case 512:case 1024:case 2048:case 4096:case 8192:case 16384:case 32768:case 65536:case 131072:case 262144:case 524288:case 1048576:case 2097152:return e+5e3;case 4194304:case 8388608:case 16777216:case 33554432:case 67108864:return-1;case 134217728:case 268435456:case 536870912:case 1073741824:return-1;default:return-1}}function AM(t,e){for(var n=t.suspendedLanes,i=t.pingedLanes,r=t.expirationTimes,s=t.pendingLanes;0<s;){var o=31-Yn(s),a=1<<o,l=r[o];l===-1?(!(a&n)||a&i)&&(r[o]=TM(a,e)):l<=e&&(t.expiredLanes|=a),s&=~a}}function kd(t){return t=t.pendingLanes&-1073741825,t!==0?t:t&1073741824?1073741824:0}function D0(){var t=pl;return pl<<=1,!(pl&4194240)&&(pl=64),t}function ef(t){for(var e=[],n=0;31>n;n++)e.push(t);return e}function Qa(t,e,n){t.pendingLanes|=e,e!==536870912&&(t.suspendedLanes=0,t.pingedLanes=0),t=t.eventTimes,e=31-Yn(e),t[e]=n}function bM(t,e){var n=t.pendingLanes&~e;t.pendingLanes=e,t.suspendedLanes=0,t.pingedLanes=0,t.expiredLanes&=e,t.mutableReadLanes&=e,t.entangledLanes&=e,e=t.entanglements;var i=t.eventTimes;for(t=t.expirationTimes;0<n;){var r=31-Yn(n),s=1<<r;e[r]=0,i[r]=-1,t[r]=-1,n&=~s}}function Kh(t,e){var n=t.entangledLanes|=e;for(t=t.entanglements;n;){var i=31-Yn(n),r=1<<i;r&e|t[i]&e&&(t[i]|=e),n&=~r}}var rt=0;function I0(t){return t&=-t,1<t?4<t?t&268435455?16:536870912:4:1}var U0,Zh,O0,F0,k0,zd=!1,gl=[],ur=null,fr=null,dr=null,Pa=new Map,La=new Map,nr=[],CM="mousedown mouseup touchcancel touchend touchstart auxclick dblclick pointercancel pointerdown pointerup dragend dragstart drop compositionend compositionstart keydown keypress keyup input textInput copy cut paste click change contextmenu reset submit".split(" ");function Pm(t,e){switch(t){case"focusin":case"focusout":ur=null;break;case"dragenter":case"dragleave":fr=null;break;case"mouseover":case"mouseout":dr=null;break;case"pointerover":case"pointerout":Pa.delete(e.pointerId);break;case"gotpointercapture":case"lostpointercapture":La.delete(e.pointerId)}}function $o(t,e,n,i,r,s){return t===null||t.nativeEvent!==s?(t={blockedOn:e,domEventName:n,eventSystemFlags:i,nativeEvent:s,targetContainers:[r]},e!==null&&(e=el(e),e!==null&&Zh(e)),t):(t.eventSystemFlags|=i,e=t.targetContainers,r!==null&&e.indexOf(r)===-1&&e.push(r),t)}function RM(t,e,n,i,r){switch(e){case"focusin":return ur=$o(ur,t,e,n,i,r),!0;case"dragenter":return fr=$o(fr,t,e,n,i,r),!0;case"mouseover":return dr=$o(dr,t,e,n,i,r),!0;case"pointerover":var s=r.pointerId;return Pa.set(s,$o(Pa.get(s)||null,t,e,n,i,r)),!0;case"gotpointercapture":return s=r.pointerId,La.set(s,$o(La.get(s)||null,t,e,n,i,r)),!0}return!1}function z0(t){var e=Qr(t.target);if(e!==null){var n=Ss(e);if(n!==null){if(e=n.tag,e===13){if(e=b0(n),e!==null){t.blockedOn=e,k0(t.priority,function(){O0(n)});return}}else if(e===3&&n.stateNode.current.memoizedState.isDehydrated){t.blockedOn=n.tag===3?n.stateNode.containerInfo:null;return}}}t.blockedOn=null}function cc(t){if(t.blockedOn!==null)return!1;for(var e=t.targetContainers;0<e.length;){var n=Bd(t.domEventName,t.eventSystemFlags,e[0],t.nativeEvent);if(n===null){n=t.nativeEvent;var i=new n.constructor(n.type,n);Id=i,n.target.dispatchEvent(i),Id=null}else return e=el(n),e!==null&&Zh(e),t.blockedOn=n,!1;e.shift()}return!0}function Lm(t,e,n){cc(t)&&n.delete(e)}function PM(){zd=!1,ur!==null&&cc(ur)&&(ur=null),fr!==null&&cc(fr)&&(fr=null),dr!==null&&cc(dr)&&(dr=null),Pa.forEach(Lm),La.forEach(Lm)}function Yo(t,e){t.blockedOn===e&&(t.blockedOn=null,zd||(zd=!0,Mn.unstable_scheduleCallback(Mn.unstable_NormalPriority,PM)))}function Na(t){function e(r){return Yo(r,t)}if(0<gl.length){Yo(gl[0],t);for(var n=1;n<gl.length;n++){var i=gl[n];i.blockedOn===t&&(i.blockedOn=null)}}for(ur!==null&&Yo(ur,t),fr!==null&&Yo(fr,t),dr!==null&&Yo(dr,t),Pa.forEach(e),La.forEach(e),n=0;n<nr.length;n++)i=nr[n],i.blockedOn===t&&(i.blockedOn=null);for(;0<nr.length&&(n=nr[0],n.blockedOn===null);)z0(n),n.blockedOn===null&&nr.shift()}var po=Hi.ReactCurrentBatchConfig,Pc=!0;function LM(t,e,n,i){var r=rt,s=po.transition;po.transition=null;try{rt=1,Qh(t,e,n,i)}finally{rt=r,po.transition=s}}function NM(t,e,n,i){var r=rt,s=po.transition;po.transition=null;try{rt=4,Qh(t,e,n,i)}finally{rt=r,po.transition=s}}function Qh(t,e,n,i){if(Pc){var r=Bd(t,e,n,i);if(r===null)ff(t,e,i,Lc,n),Pm(t,i);else if(RM(r,t,e,n,i))i.stopPropagation();else if(Pm(t,i),e&4&&-1<CM.indexOf(t)){for(;r!==null;){var s=el(r);if(s!==null&&U0(s),s=Bd(t,e,n,i),s===null&&ff(t,e,i,Lc,n),s===r)break;r=s}r!==null&&i.stopPropagation()}else ff(t,e,i,null,n)}}var Lc=null;function Bd(t,e,n,i){if(Lc=null,t=Yh(i),t=Qr(t),t!==null)if(e=Ss(t),e===null)t=null;else if(n=e.tag,n===13){if(t=b0(e),t!==null)return t;t=null}else if(n===3){if(e.stateNode.current.memoizedState.isDehydrated)return e.tag===3?e.stateNode.containerInfo:null;t=null}else e!==t&&(t=null);return Lc=t,null}function B0(t){switch(t){case"cancel":case"click":case"close":case"contextmenu":case"copy":case"cut":case"auxclick":case"dblclick":case"dragend":case"dragstart":case"drop":case"focusin":case"focusout":case"input":case"invalid":case"keydown":case"keypress":case"keyup":case"mousedown":case"mouseup":case"paste":case"pause":case"play":case"pointercancel":case"pointerdown":case"pointerup":case"ratechange":case"reset":case"resize":case"seeked":case"submit":case"touchcancel":case"touchend":case"touchstart":case"volumechange":case"change":case"selectionchange":case"textInput":case"compositionstart":case"compositionend":case"compositionupdate":case"beforeblur":case"afterblur":case"beforeinput":case"blur":case"fullscreenchange":case"focus":case"hashchange":case"popstate":case"select":case"selectstart":return 1;case"drag":case"dragenter":case"dragexit":case"dragleave":case"dragover":case"mousemove":case"mouseout":case"mouseover":case"pointermove":case"pointerout":case"pointerover":case"scroll":case"toggle":case"touchmove":case"wheel":case"mouseenter":case"mouseleave":case"pointerenter":case"pointerleave":return 4;case"message":switch(xM()){case qh:return 1;case L0:return 4;case Cc:case yM:return 16;case N0:return 536870912;default:return 16}default:return 16}}var or=null,Jh=null,uc=null;function H0(){if(uc)return uc;var t,e=Jh,n=e.length,i,r="value"in or?or.value:or.textContent,s=r.length;for(t=0;t<n&&e[t]===r[t];t++);var o=n-t;for(i=1;i<=o&&e[n-i]===r[s-i];i++);return uc=r.slice(t,1<i?1-i:void 0)}function fc(t){var e=t.keyCode;return"charCode"in t?(t=t.charCode,t===0&&e===13&&(t=13)):t=e,t===10&&(t=13),32<=t||t===13?t:0}function vl(){return!0}function Nm(){return!1}function Tn(t){function e(n,i,r,s,o){this._reactName=n,this._targetInst=r,this.type=i,this.nativeEvent=s,this.target=o,this.currentTarget=null;for(var a in t)t.hasOwnProperty(a)&&(n=t[a],this[a]=n?n(s):s[a]);return this.isDefaultPrevented=(s.defaultPrevented!=null?s.defaultPrevented:s.returnValue===!1)?vl:Nm,this.isPropagationStopped=Nm,this}return gt(e.prototype,{preventDefault:function(){this.defaultPrevented=!0;var n=this.nativeEvent;n&&(n.preventDefault?n.preventDefault():typeof n.returnValue!="unknown"&&(n.returnValue=!1),this.isDefaultPrevented=vl)},stopPropagation:function(){var n=this.nativeEvent;n&&(n.stopPropagation?n.stopPropagation():typeof n.cancelBubble!="unknown"&&(n.cancelBubble=!0),this.isPropagationStopped=vl)},persist:function(){},isPersistent:vl}),e}var ko={eventPhase:0,bubbles:0,cancelable:0,timeStamp:function(t){return t.timeStamp||Date.now()},defaultPrevented:0,isTrusted:0},ep=Tn(ko),Ja=gt({},ko,{view:0,detail:0}),DM=Tn(Ja),tf,nf,qo,pu=gt({},Ja,{screenX:0,screenY:0,clientX:0,clientY:0,pageX:0,pageY:0,ctrlKey:0,shiftKey:0,altKey:0,metaKey:0,getModifierState:tp,button:0,buttons:0,relatedTarget:function(t){return t.relatedTarget===void 0?t.fromElement===t.srcElement?t.toElement:t.fromElement:t.relatedTarget},movementX:function(t){return"movementX"in t?t.movementX:(t!==qo&&(qo&&t.type==="mousemove"?(tf=t.screenX-qo.screenX,nf=t.screenY-qo.screenY):nf=tf=0,qo=t),tf)},movementY:function(t){return"movementY"in t?t.movementY:nf}}),Dm=Tn(pu),IM=gt({},pu,{dataTransfer:0}),UM=Tn(IM),OM=gt({},Ja,{relatedTarget:0}),rf=Tn(OM),FM=gt({},ko,{animationName:0,elapsedTime:0,pseudoElement:0}),kM=Tn(FM),zM=gt({},ko,{clipboardData:function(t){return"clipboardData"in t?t.clipboardData:window.clipboardData}}),BM=Tn(zM),HM=gt({},ko,{data:0}),Im=Tn(HM),GM={Esc:"Escape",Spacebar:" ",Left:"ArrowLeft",Up:"ArrowUp",Right:"ArrowRight",Down:"ArrowDown",Del:"Delete",Win:"OS",Menu:"ContextMenu",Apps:"ContextMenu",Scroll:"ScrollLock",MozPrintableKey:"Unidentified"},VM={8:"Backspace",9:"Tab",12:"Clear",13:"Enter",16:"Shift",17:"Control",18:"Alt",19:"Pause",20:"CapsLock",27:"Escape",32:" ",33:"PageUp",34:"PageDown",35:"End",36:"Home",37:"ArrowLeft",38:"ArrowUp",39:"ArrowRight",40:"ArrowDown",45:"Insert",46:"Delete",112:"F1",113:"F2",114:"F3",115:"F4",116:"F5",117:"F6",118:"F7",119:"F8",120:"F9",121:"F10",122:"F11",123:"F12",144:"NumLock",145:"ScrollLock",224:"Meta"},WM={Alt:"altKey",Control:"ctrlKey",Meta:"metaKey",Shift:"shiftKey"};function jM(t){var e=this.nativeEvent;return e.getModifierState?e.getModifierState(t):(t=WM[t])?!!e[t]:!1}function tp(){return jM}var XM=gt({},Ja,{key:function(t){if(t.key){var e=GM[t.key]||t.key;if(e!=="Unidentified")return e}return t.type==="keypress"?(t=fc(t),t===13?"Enter":String.fromCharCode(t)):t.type==="keydown"||t.type==="keyup"?VM[t.keyCode]||"Unidentified":""},code:0,location:0,ctrlKey:0,shiftKey:0,altKey:0,metaKey:0,repeat:0,locale:0,getModifierState:tp,charCode:function(t){return t.type==="keypress"?fc(t):0},keyCode:function(t){return t.type==="keydown"||t.type==="keyup"?t.keyCode:0},which:function(t){return t.type==="keypress"?fc(t):t.type==="keydown"||t.type==="keyup"?t.keyCode:0}}),$M=Tn(XM),YM=gt({},pu,{pointerId:0,width:0,height:0,pressure:0,tangentialPressure:0,tiltX:0,tiltY:0,twist:0,pointerType:0,isPrimary:0}),Um=Tn(YM),qM=gt({},Ja,{touches:0,targetTouches:0,changedTouches:0,altKey:0,metaKey:0,ctrlKey:0,shiftKey:0,getModifierState:tp}),KM=Tn(qM),ZM=gt({},ko,{propertyName:0,elapsedTime:0,pseudoElement:0}),QM=Tn(ZM),JM=gt({},pu,{deltaX:function(t){return"deltaX"in t?t.deltaX:"wheelDeltaX"in t?-t.wheelDeltaX:0},deltaY:function(t){return"deltaY"in t?t.deltaY:"wheelDeltaY"in t?-t.wheelDeltaY:"wheelDelta"in t?-t.wheelDelta:0},deltaZ:0,deltaMode:0}),ew=Tn(JM),tw=[9,13,27,32],np=Ui&&"CompositionEvent"in window,_a=null;Ui&&"documentMode"in document&&(_a=document.documentMode);var nw=Ui&&"TextEvent"in window&&!_a,G0=Ui&&(!np||_a&&8<_a&&11>=_a),Om=" ",Fm=!1;function V0(t,e){switch(t){case"keyup":return tw.indexOf(e.keyCode)!==-1;case"keydown":return e.keyCode!==229;case"keypress":case"mousedown":case"focusout":return!0;default:return!1}}function W0(t){return t=t.detail,typeof t=="object"&&"data"in t?t.data:null}var Zs=!1;function iw(t,e){switch(t){case"compositionend":return W0(e);case"keypress":return e.which!==32?null:(Fm=!0,Om);case"textInput":return t=e.data,t===Om&&Fm?null:t;default:return null}}function rw(t,e){if(Zs)return t==="compositionend"||!np&&V0(t,e)?(t=H0(),uc=Jh=or=null,Zs=!1,t):null;switch(t){case"paste":return null;case"keypress":if(!(e.ctrlKey||e.altKey||e.metaKey)||e.ctrlKey&&e.altKey){if(e.char&&1<e.char.length)return e.char;if(e.which)return String.fromCharCode(e.which)}return null;case"compositionend":return G0&&e.locale!=="ko"?null:e.data;default:return null}}var sw={color:!0,date:!0,datetime:!0,"datetime-local":!0,email:!0,month:!0,number:!0,password:!0,range:!0,search:!0,tel:!0,text:!0,time:!0,url:!0,week:!0};function km(t){var e=t&&t.nodeName&&t.nodeName.toLowerCase();return e==="input"?!!sw[t.type]:e==="textarea"}function j0(t,e,n,i){E0(i),e=Nc(e,"onChange"),0<e.length&&(n=new ep("onChange","change",null,n,i),t.push({event:n,listeners:e}))}var xa=null,Da=null;function ow(t){nx(t,0)}function mu(t){var e=eo(t);if(m0(e))return t}function aw(t,e){if(t==="change")return e}var X0=!1;if(Ui){var sf;if(Ui){var of="oninput"in document;if(!of){var zm=document.createElement("div");zm.setAttribute("oninput","return;"),of=typeof zm.oninput=="function"}sf=of}else sf=!1;X0=sf&&(!document.documentMode||9<document.documentMode)}function Bm(){xa&&(xa.detachEvent("onpropertychange",$0),Da=xa=null)}function $0(t){if(t.propertyName==="value"&&mu(Da)){var e=[];j0(e,Da,t,Yh(t)),A0(ow,e)}}function lw(t,e,n){t==="focusin"?(Bm(),xa=e,Da=n,xa.attachEvent("onpropertychange",$0)):t==="focusout"&&Bm()}function cw(t){if(t==="selectionchange"||t==="keyup"||t==="keydown")return mu(Da)}function uw(t,e){if(t==="click")return mu(e)}function fw(t,e){if(t==="input"||t==="change")return mu(e)}function dw(t,e){return t===e&&(t!==0||1/t===1/e)||t!==t&&e!==e}var Qn=typeof Object.is=="function"?Object.is:dw;function Ia(t,e){if(Qn(t,e))return!0;if(typeof t!="object"||t===null||typeof e!="object"||e===null)return!1;var n=Object.keys(t),i=Object.keys(e);if(n.length!==i.length)return!1;for(i=0;i<n.length;i++){var r=n[i];if(!Ed.call(e,r)||!Qn(t[r],e[r]))return!1}return!0}function Hm(t){for(;t&&t.firstChild;)t=t.firstChild;return t}function Gm(t,e){var n=Hm(t);t=0;for(var i;n;){if(n.nodeType===3){if(i=t+n.textContent.length,t<=e&&i>=e)return{node:n,offset:e-t};t=i}e:{for(;n;){if(n.nextSibling){n=n.nextSibling;break e}n=n.parentNode}n=void 0}n=Hm(n)}}function Y0(t,e){return t&&e?t===e?!0:t&&t.nodeType===3?!1:e&&e.nodeType===3?Y0(t,e.parentNode):"contains"in t?t.contains(e):t.compareDocumentPosition?!!(t.compareDocumentPosition(e)&16):!1:!1}function q0(){for(var t=window,e=Tc();e instanceof t.HTMLIFrameElement;){try{var n=typeof e.contentWindow.location.href=="string"}catch{n=!1}if(n)t=e.contentWindow;else break;e=Tc(t.document)}return e}function ip(t){var e=t&&t.nodeName&&t.nodeName.toLowerCase();return e&&(e==="input"&&(t.type==="text"||t.type==="search"||t.type==="tel"||t.type==="url"||t.type==="password")||e==="textarea"||t.contentEditable==="true")}function hw(t){var e=q0(),n=t.focusedElem,i=t.selectionRange;if(e!==n&&n&&n.ownerDocument&&Y0(n.ownerDocument.documentElement,n)){if(i!==null&&ip(n)){if(e=i.start,t=i.end,t===void 0&&(t=e),"selectionStart"in n)n.selectionStart=e,n.selectionEnd=Math.min(t,n.value.length);else if(t=(e=n.ownerDocument||document)&&e.defaultView||window,t.getSelection){t=t.getSelection();var r=n.textContent.length,s=Math.min(i.start,r);i=i.end===void 0?s:Math.min(i.end,r),!t.extend&&s>i&&(r=i,i=s,s=r),r=Gm(n,s);var o=Gm(n,i);r&&o&&(t.rangeCount!==1||t.anchorNode!==r.node||t.anchorOffset!==r.offset||t.focusNode!==o.node||t.focusOffset!==o.offset)&&(e=e.createRange(),e.setStart(r.node,r.offset),t.removeAllRanges(),s>i?(t.addRange(e),t.extend(o.node,o.offset)):(e.setEnd(o.node,o.offset),t.addRange(e)))}}for(e=[],t=n;t=t.parentNode;)t.nodeType===1&&e.push({element:t,left:t.scrollLeft,top:t.scrollTop});for(typeof n.focus=="function"&&n.focus(),n=0;n<e.length;n++)t=e[n],t.element.scrollLeft=t.left,t.element.scrollTop=t.top}}var pw=Ui&&"documentMode"in document&&11>=document.documentMode,Qs=null,Hd=null,ya=null,Gd=!1;function Vm(t,e,n){var i=n.window===n?n.document:n.nodeType===9?n:n.ownerDocument;Gd||Qs==null||Qs!==Tc(i)||(i=Qs,"selectionStart"in i&&ip(i)?i={start:i.selectionStart,end:i.selectionEnd}:(i=(i.ownerDocument&&i.ownerDocument.defaultView||window).getSelection(),i={anchorNode:i.anchorNode,anchorOffset:i.anchorOffset,focusNode:i.focusNode,focusOffset:i.focusOffset}),ya&&Ia(ya,i)||(ya=i,i=Nc(Hd,"onSelect"),0<i.length&&(e=new ep("onSelect","select",null,e,n),t.push({event:e,listeners:i}),e.target=Qs)))}function _l(t,e){var n={};return n[t.toLowerCase()]=e.toLowerCase(),n["Webkit"+t]="webkit"+e,n["Moz"+t]="moz"+e,n}var Js={animationend:_l("Animation","AnimationEnd"),animationiteration:_l("Animation","AnimationIteration"),animationstart:_l("Animation","AnimationStart"),transitionend:_l("Transition","TransitionEnd")},af={},K0={};Ui&&(K0=document.createElement("div").style,"AnimationEvent"in window||(delete Js.animationend.animation,delete Js.animationiteration.animation,delete Js.animationstart.animation),"TransitionEvent"in window||delete Js.transitionend.transition);function gu(t){if(af[t])return af[t];if(!Js[t])return t;var e=Js[t],n;for(n in e)if(e.hasOwnProperty(n)&&n in K0)return af[t]=e[n];return t}var Z0=gu("animationend"),Q0=gu("animationiteration"),J0=gu("animationstart"),ex=gu("transitionend"),tx=new Map,Wm="abort auxClick cancel canPlay canPlayThrough click close contextMenu copy cut drag dragEnd dragEnter dragExit dragLeave dragOver dragStart drop durationChange emptied encrypted ended error gotPointerCapture input invalid keyDown keyPress keyUp load loadedData loadedMetadata loadStart lostPointerCapture mouseDown mouseMove mouseOut mouseOver mouseUp paste pause play playing pointerCancel pointerDown pointerMove pointerOut pointerOver pointerUp progress rateChange reset resize seeked seeking stalled submit suspend timeUpdate touchCancel touchEnd touchStart volumeChange scroll toggle touchMove waiting wheel".split(" ");function Pr(t,e){tx.set(t,e),ys(e,[t])}for(var lf=0;lf<Wm.length;lf++){var cf=Wm[lf],mw=cf.toLowerCase(),gw=cf[0].toUpperCase()+cf.slice(1);Pr(mw,"on"+gw)}Pr(Z0,"onAnimationEnd");Pr(Q0,"onAnimationIteration");Pr(J0,"onAnimationStart");Pr("dblclick","onDoubleClick");Pr("focusin","onFocus");Pr("focusout","onBlur");Pr(ex,"onTransitionEnd");Mo("onMouseEnter",["mouseout","mouseover"]);Mo("onMouseLeave",["mouseout","mouseover"]);Mo("onPointerEnter",["pointerout","pointerover"]);Mo("onPointerLeave",["pointerout","pointerover"]);ys("onChange","change click focusin focusout input keydown keyup selectionchange".split(" "));ys("onSelect","focusout contextmenu dragend focusin keydown keyup mousedown mouseup selectionchange".split(" "));ys("onBeforeInput",["compositionend","keypress","textInput","paste"]);ys("onCompositionEnd","compositionend focusout keydown keypress keyup mousedown".split(" "));ys("onCompositionStart","compositionstart focusout keydown keypress keyup mousedown".split(" "));ys("onCompositionUpdate","compositionupdate focusout keydown keypress keyup mousedown".split(" "));var da="abort canplay canplaythrough durationchange emptied encrypted ended error loadeddata loadedmetadata loadstart pause play playing progress ratechange resize seeked seeking stalled suspend timeupdate volumechange waiting".split(" "),vw=new Set("cancel close invalid load scroll toggle".split(" ").concat(da));function jm(t,e,n){var i=t.type||"unknown-event";t.currentTarget=n,mM(i,e,void 0,t),t.currentTarget=null}function nx(t,e){e=(e&4)!==0;for(var n=0;n<t.length;n++){var i=t[n],r=i.event;i=i.listeners;e:{var s=void 0;if(e)for(var o=i.length-1;0<=o;o--){var a=i[o],l=a.instance,c=a.currentTarget;if(a=a.listener,l!==s&&r.isPropagationStopped())break e;jm(r,a,c),s=l}else for(o=0;o<i.length;o++){if(a=i[o],l=a.instance,c=a.currentTarget,a=a.listener,l!==s&&r.isPropagationStopped())break e;jm(r,a,c),s=l}}}if(bc)throw t=Fd,bc=!1,Fd=null,t}function lt(t,e){var n=e[$d];n===void 0&&(n=e[$d]=new Set);var i=t+"__bubble";n.has(i)||(ix(e,t,2,!1),n.add(i))}function uf(t,e,n){var i=0;e&&(i|=4),ix(n,t,i,e)}var xl="_reactListening"+Math.random().toString(36).slice(2);function Ua(t){if(!t[xl]){t[xl]=!0,u0.forEach(function(n){n!=="selectionchange"&&(vw.has(n)||uf(n,!1,t),uf(n,!0,t))});var e=t.nodeType===9?t:t.ownerDocument;e===null||e[xl]||(e[xl]=!0,uf("selectionchange",!1,e))}}function ix(t,e,n,i){switch(B0(e)){case 1:var r=LM;break;case 4:r=NM;break;default:r=Qh}n=r.bind(null,e,n,t),r=void 0,!Od||e!=="touchstart"&&e!=="touchmove"&&e!=="wheel"||(r=!0),i?r!==void 0?t.addEventListener(e,n,{capture:!0,passive:r}):t.addEventListener(e,n,!0):r!==void 0?t.addEventListener(e,n,{passive:r}):t.addEventListener(e,n,!1)}function ff(t,e,n,i,r){var s=i;if(!(e&1)&&!(e&2)&&i!==null)e:for(;;){if(i===null)return;var o=i.tag;if(o===3||o===4){var a=i.stateNode.containerInfo;if(a===r||a.nodeType===8&&a.parentNode===r)break;if(o===4)for(o=i.return;o!==null;){var l=o.tag;if((l===3||l===4)&&(l=o.stateNode.containerInfo,l===r||l.nodeType===8&&l.parentNode===r))return;o=o.return}for(;a!==null;){if(o=Qr(a),o===null)return;if(l=o.tag,l===5||l===6){i=s=o;continue e}a=a.parentNode}}i=i.return}A0(function(){var c=s,f=Yh(n),h=[];e:{var u=tx.get(t);if(u!==void 0){var p=ep,v=t;switch(t){case"keypress":if(fc(n)===0)break e;case"keydown":case"keyup":p=$M;break;case"focusin":v="focus",p=rf;break;case"focusout":v="blur",p=rf;break;case"beforeblur":case"afterblur":p=rf;break;case"click":if(n.button===2)break e;case"auxclick":case"dblclick":case"mousedown":case"mousemove":case"mouseup":case"mouseout":case"mouseover":case"contextmenu":p=Dm;break;case"drag":case"dragend":case"dragenter":case"dragexit":case"dragleave":case"dragover":case"dragstart":case"drop":p=UM;break;case"touchcancel":case"touchend":case"touchmove":case"touchstart":p=KM;break;case Z0:case Q0:case J0:p=kM;break;case ex:p=QM;break;case"scroll":p=DM;break;case"wheel":p=ew;break;case"copy":case"cut":case"paste":p=BM;break;case"gotpointercapture":case"lostpointercapture":case"pointercancel":case"pointerdown":case"pointermove":case"pointerout":case"pointerover":case"pointerup":p=Um}var g=(e&4)!==0,m=!g&&t==="scroll",d=g?u!==null?u+"Capture":null:u;g=[];for(var x=c,_;x!==null;){_=x;var S=_.stateNode;if(_.tag===5&&S!==null&&(_=S,d!==null&&(S=Ra(x,d),S!=null&&g.push(Oa(x,S,_)))),m)break;x=x.return}0<g.length&&(u=new p(u,v,null,n,f),h.push({event:u,listeners:g}))}}if(!(e&7)){e:{if(u=t==="mouseover"||t==="pointerover",p=t==="mouseout"||t==="pointerout",u&&n!==Id&&(v=n.relatedTarget||n.fromElement)&&(Qr(v)||v[Oi]))break e;if((p||u)&&(u=f.window===f?f:(u=f.ownerDocument)?u.defaultView||u.parentWindow:window,p?(v=n.relatedTarget||n.toElement,p=c,v=v?Qr(v):null,v!==null&&(m=Ss(v),v!==m||v.tag!==5&&v.tag!==6)&&(v=null)):(p=null,v=c),p!==v)){if(g=Dm,S="onMouseLeave",d="onMouseEnter",x="mouse",(t==="pointerout"||t==="pointerover")&&(g=Um,S="onPointerLeave",d="onPointerEnter",x="pointer"),m=p==null?u:eo(p),_=v==null?u:eo(v),u=new g(S,x+"leave",p,n,f),u.target=m,u.relatedTarget=_,S=null,Qr(f)===c&&(g=new g(d,x+"enter",v,n,f),g.target=_,g.relatedTarget=m,S=g),m=S,p&&v)t:{for(g=p,d=v,x=0,_=g;_;_=Ms(_))x++;for(_=0,S=d;S;S=Ms(S))_++;for(;0<x-_;)g=Ms(g),x--;for(;0<_-x;)d=Ms(d),_--;for(;x--;){if(g===d||d!==null&&g===d.alternate)break t;g=Ms(g),d=Ms(d)}g=null}else g=null;p!==null&&Xm(h,u,p,g,!1),v!==null&&m!==null&&Xm(h,m,v,g,!0)}}e:{if(u=c?eo(c):window,p=u.nodeName&&u.nodeName.toLowerCase(),p==="select"||p==="input"&&u.type==="file")var A=aw;else if(km(u))if(X0)A=fw;else{A=cw;var E=lw}else(p=u.nodeName)&&p.toLowerCase()==="input"&&(u.type==="checkbox"||u.type==="radio")&&(A=uw);if(A&&(A=A(t,c))){j0(h,A,n,f);break e}E&&E(t,u,c),t==="focusout"&&(E=u._wrapperState)&&E.controlled&&u.type==="number"&&Rd(u,"number",u.value)}switch(E=c?eo(c):window,t){case"focusin":(km(E)||E.contentEditable==="true")&&(Qs=E,Hd=c,ya=null);break;case"focusout":ya=Hd=Qs=null;break;case"mousedown":Gd=!0;break;case"contextmenu":case"mouseup":case"dragend":Gd=!1,Vm(h,n,f);break;case"selectionchange":if(pw)break;case"keydown":case"keyup":Vm(h,n,f)}var y;if(np)e:{switch(t){case"compositionstart":var D="onCompositionStart";break e;case"compositionend":D="onCompositionEnd";break e;case"compositionupdate":D="onCompositionUpdate";break e}D=void 0}else Zs?V0(t,n)&&(D="onCompositionEnd"):t==="keydown"&&n.keyCode===229&&(D="onCompositionStart");D&&(G0&&n.locale!=="ko"&&(Zs||D!=="onCompositionStart"?D==="onCompositionEnd"&&Zs&&(y=H0()):(or=f,Jh="value"in or?or.value:or.textContent,Zs=!0)),E=Nc(c,D),0<E.length&&(D=new Im(D,t,null,n,f),h.push({event:D,listeners:E}),y?D.data=y:(y=W0(n),y!==null&&(D.data=y)))),(y=nw?iw(t,n):rw(t,n))&&(c=Nc(c,"onBeforeInput"),0<c.length&&(f=new Im("onBeforeInput","beforeinput",null,n,f),h.push({event:f,listeners:c}),f.data=y))}nx(h,e)})}function Oa(t,e,n){return{instance:t,listener:e,currentTarget:n}}function Nc(t,e){for(var n=e+"Capture",i=[];t!==null;){var r=t,s=r.stateNode;r.tag===5&&s!==null&&(r=s,s=Ra(t,n),s!=null&&i.unshift(Oa(t,s,r)),s=Ra(t,e),s!=null&&i.push(Oa(t,s,r))),t=t.return}return i}function Ms(t){if(t===null)return null;do t=t.return;while(t&&t.tag!==5);return t||null}function Xm(t,e,n,i,r){for(var s=e._reactName,o=[];n!==null&&n!==i;){var a=n,l=a.alternate,c=a.stateNode;if(l!==null&&l===i)break;a.tag===5&&c!==null&&(a=c,r?(l=Ra(n,s),l!=null&&o.unshift(Oa(n,l,a))):r||(l=Ra(n,s),l!=null&&o.push(Oa(n,l,a)))),n=n.return}o.length!==0&&t.push({event:e,listeners:o})}var _w=/\r\n?/g,xw=/\u0000|\uFFFD/g;function $m(t){return(typeof t=="string"?t:""+t).replace(_w,`
`).replace(xw,"")}function yl(t,e,n){if(e=$m(e),$m(t)!==e&&n)throw Error(ce(425))}function Dc(){}var Vd=null,Wd=null;function jd(t,e){return t==="textarea"||t==="noscript"||typeof e.children=="string"||typeof e.children=="number"||typeof e.dangerouslySetInnerHTML=="object"&&e.dangerouslySetInnerHTML!==null&&e.dangerouslySetInnerHTML.__html!=null}var Xd=typeof setTimeout=="function"?setTimeout:void 0,yw=typeof clearTimeout=="function"?clearTimeout:void 0,Ym=typeof Promise=="function"?Promise:void 0,Sw=typeof queueMicrotask=="function"?queueMicrotask:typeof Ym<"u"?function(t){return Ym.resolve(null).then(t).catch(Ew)}:Xd;function Ew(t){setTimeout(function(){throw t})}function df(t,e){var n=e,i=0;do{var r=n.nextSibling;if(t.removeChild(n),r&&r.nodeType===8)if(n=r.data,n==="/$"){if(i===0){t.removeChild(r),Na(e);return}i--}else n!=="$"&&n!=="$?"&&n!=="$!"||i++;n=r}while(n);Na(e)}function hr(t){for(;t!=null;t=t.nextSibling){var e=t.nodeType;if(e===1||e===3)break;if(e===8){if(e=t.data,e==="$"||e==="$!"||e==="$?")break;if(e==="/$")return null}}return t}function qm(t){t=t.previousSibling;for(var e=0;t;){if(t.nodeType===8){var n=t.data;if(n==="$"||n==="$!"||n==="$?"){if(e===0)return t;e--}else n==="/$"&&e++}t=t.previousSibling}return null}var zo=Math.random().toString(36).slice(2),oi="__reactFiber$"+zo,Fa="__reactProps$"+zo,Oi="__reactContainer$"+zo,$d="__reactEvents$"+zo,Mw="__reactListeners$"+zo,ww="__reactHandles$"+zo;function Qr(t){var e=t[oi];if(e)return e;for(var n=t.parentNode;n;){if(e=n[Oi]||n[oi]){if(n=e.alternate,e.child!==null||n!==null&&n.child!==null)for(t=qm(t);t!==null;){if(n=t[oi])return n;t=qm(t)}return e}t=n,n=t.parentNode}return null}function el(t){return t=t[oi]||t[Oi],!t||t.tag!==5&&t.tag!==6&&t.tag!==13&&t.tag!==3?null:t}function eo(t){if(t.tag===5||t.tag===6)return t.stateNode;throw Error(ce(33))}function vu(t){return t[Fa]||null}var Yd=[],to=-1;function Lr(t){return{current:t}}function ut(t){0>to||(t.current=Yd[to],Yd[to]=null,to--)}function at(t,e){to++,Yd[to]=t.current,t.current=e}var wr={},jt=Lr(wr),cn=Lr(!1),cs=wr;function wo(t,e){var n=t.type.contextTypes;if(!n)return wr;var i=t.stateNode;if(i&&i.__reactInternalMemoizedUnmaskedChildContext===e)return i.__reactInternalMemoizedMaskedChildContext;var r={},s;for(s in n)r[s]=e[s];return i&&(t=t.stateNode,t.__reactInternalMemoizedUnmaskedChildContext=e,t.__reactInternalMemoizedMaskedChildContext=r),r}function un(t){return t=t.childContextTypes,t!=null}function Ic(){ut(cn),ut(jt)}function Km(t,e,n){if(jt.current!==wr)throw Error(ce(168));at(jt,e),at(cn,n)}function rx(t,e,n){var i=t.stateNode;if(e=e.childContextTypes,typeof i.getChildContext!="function")return n;i=i.getChildContext();for(var r in i)if(!(r in e))throw Error(ce(108,lM(t)||"Unknown",r));return gt({},n,i)}function Uc(t){return t=(t=t.stateNode)&&t.__reactInternalMemoizedMergedChildContext||wr,cs=jt.current,at(jt,t),at(cn,cn.current),!0}function Zm(t,e,n){var i=t.stateNode;if(!i)throw Error(ce(169));n?(t=rx(t,e,cs),i.__reactInternalMemoizedMergedChildContext=t,ut(cn),ut(jt),at(jt,t)):ut(cn),at(cn,n)}var wi=null,_u=!1,hf=!1;function sx(t){wi===null?wi=[t]:wi.push(t)}function Tw(t){_u=!0,sx(t)}function Nr(){if(!hf&&wi!==null){hf=!0;var t=0,e=rt;try{var n=wi;for(rt=1;t<n.length;t++){var i=n[t];do i=i(!0);while(i!==null)}wi=null,_u=!1}catch(r){throw wi!==null&&(wi=wi.slice(t+1)),P0(qh,Nr),r}finally{rt=e,hf=!1}}return null}var no=[],io=0,Oc=null,Fc=0,Rn=[],Pn=0,us=null,bi=1,Ci="";function Xr(t,e){no[io++]=Fc,no[io++]=Oc,Oc=t,Fc=e}function ox(t,e,n){Rn[Pn++]=bi,Rn[Pn++]=Ci,Rn[Pn++]=us,us=t;var i=bi;t=Ci;var r=32-Yn(i)-1;i&=~(1<<r),n+=1;var s=32-Yn(e)+r;if(30<s){var o=r-r%5;s=(i&(1<<o)-1).toString(32),i>>=o,r-=o,bi=1<<32-Yn(e)+r|n<<r|i,Ci=s+t}else bi=1<<s|n<<r|i,Ci=t}function rp(t){t.return!==null&&(Xr(t,1),ox(t,1,0))}function sp(t){for(;t===Oc;)Oc=no[--io],no[io]=null,Fc=no[--io],no[io]=null;for(;t===us;)us=Rn[--Pn],Rn[Pn]=null,Ci=Rn[--Pn],Rn[Pn]=null,bi=Rn[--Pn],Rn[Pn]=null}var yn=null,xn=null,ft=!1,Wn=null;function ax(t,e){var n=In(5,null,null,0);n.elementType="DELETED",n.stateNode=e,n.return=t,e=t.deletions,e===null?(t.deletions=[n],t.flags|=16):e.push(n)}function Qm(t,e){switch(t.tag){case 5:var n=t.type;return e=e.nodeType!==1||n.toLowerCase()!==e.nodeName.toLowerCase()?null:e,e!==null?(t.stateNode=e,yn=t,xn=hr(e.firstChild),!0):!1;case 6:return e=t.pendingProps===""||e.nodeType!==3?null:e,e!==null?(t.stateNode=e,yn=t,xn=null,!0):!1;case 13:return e=e.nodeType!==8?null:e,e!==null?(n=us!==null?{id:bi,overflow:Ci}:null,t.memoizedState={dehydrated:e,treeContext:n,retryLane:1073741824},n=In(18,null,null,0),n.stateNode=e,n.return=t,t.child=n,yn=t,xn=null,!0):!1;default:return!1}}function qd(t){return(t.mode&1)!==0&&(t.flags&128)===0}function Kd(t){if(ft){var e=xn;if(e){var n=e;if(!Qm(t,e)){if(qd(t))throw Error(ce(418));e=hr(n.nextSibling);var i=yn;e&&Qm(t,e)?ax(i,n):(t.flags=t.flags&-4097|2,ft=!1,yn=t)}}else{if(qd(t))throw Error(ce(418));t.flags=t.flags&-4097|2,ft=!1,yn=t}}}function Jm(t){for(t=t.return;t!==null&&t.tag!==5&&t.tag!==3&&t.tag!==13;)t=t.return;yn=t}function Sl(t){if(t!==yn)return!1;if(!ft)return Jm(t),ft=!0,!1;var e;if((e=t.tag!==3)&&!(e=t.tag!==5)&&(e=t.type,e=e!=="head"&&e!=="body"&&!jd(t.type,t.memoizedProps)),e&&(e=xn)){if(qd(t))throw lx(),Error(ce(418));for(;e;)ax(t,e),e=hr(e.nextSibling)}if(Jm(t),t.tag===13){if(t=t.memoizedState,t=t!==null?t.dehydrated:null,!t)throw Error(ce(317));e:{for(t=t.nextSibling,e=0;t;){if(t.nodeType===8){var n=t.data;if(n==="/$"){if(e===0){xn=hr(t.nextSibling);break e}e--}else n!=="$"&&n!=="$!"&&n!=="$?"||e++}t=t.nextSibling}xn=null}}else xn=yn?hr(t.stateNode.nextSibling):null;return!0}function lx(){for(var t=xn;t;)t=hr(t.nextSibling)}function To(){xn=yn=null,ft=!1}function op(t){Wn===null?Wn=[t]:Wn.push(t)}var Aw=Hi.ReactCurrentBatchConfig;function Ko(t,e,n){if(t=n.ref,t!==null&&typeof t!="function"&&typeof t!="object"){if(n._owner){if(n=n._owner,n){if(n.tag!==1)throw Error(ce(309));var i=n.stateNode}if(!i)throw Error(ce(147,t));var r=i,s=""+t;return e!==null&&e.ref!==null&&typeof e.ref=="function"&&e.ref._stringRef===s?e.ref:(e=function(o){var a=r.refs;o===null?delete a[s]:a[s]=o},e._stringRef=s,e)}if(typeof t!="string")throw Error(ce(284));if(!n._owner)throw Error(ce(290,t))}return t}function El(t,e){throw t=Object.prototype.toString.call(e),Error(ce(31,t==="[object Object]"?"object with keys {"+Object.keys(e).join(", ")+"}":t))}function eg(t){var e=t._init;return e(t._payload)}function cx(t){function e(d,x){if(t){var _=d.deletions;_===null?(d.deletions=[x],d.flags|=16):_.push(x)}}function n(d,x){if(!t)return null;for(;x!==null;)e(d,x),x=x.sibling;return null}function i(d,x){for(d=new Map;x!==null;)x.key!==null?d.set(x.key,x):d.set(x.index,x),x=x.sibling;return d}function r(d,x){return d=vr(d,x),d.index=0,d.sibling=null,d}function s(d,x,_){return d.index=_,t?(_=d.alternate,_!==null?(_=_.index,_<x?(d.flags|=2,x):_):(d.flags|=2,x)):(d.flags|=1048576,x)}function o(d){return t&&d.alternate===null&&(d.flags|=2),d}function a(d,x,_,S){return x===null||x.tag!==6?(x=yf(_,d.mode,S),x.return=d,x):(x=r(x,_),x.return=d,x)}function l(d,x,_,S){var A=_.type;return A===Ks?f(d,x,_.props.children,S,_.key):x!==null&&(x.elementType===A||typeof A=="object"&&A!==null&&A.$$typeof===Ji&&eg(A)===x.type)?(S=r(x,_.props),S.ref=Ko(d,x,_),S.return=d,S):(S=_c(_.type,_.key,_.props,null,d.mode,S),S.ref=Ko(d,x,_),S.return=d,S)}function c(d,x,_,S){return x===null||x.tag!==4||x.stateNode.containerInfo!==_.containerInfo||x.stateNode.implementation!==_.implementation?(x=Sf(_,d.mode,S),x.return=d,x):(x=r(x,_.children||[]),x.return=d,x)}function f(d,x,_,S,A){return x===null||x.tag!==7?(x=ns(_,d.mode,S,A),x.return=d,x):(x=r(x,_),x.return=d,x)}function h(d,x,_){if(typeof x=="string"&&x!==""||typeof x=="number")return x=yf(""+x,d.mode,_),x.return=d,x;if(typeof x=="object"&&x!==null){switch(x.$$typeof){case fl:return _=_c(x.type,x.key,x.props,null,d.mode,_),_.ref=Ko(d,null,x),_.return=d,_;case qs:return x=Sf(x,d.mode,_),x.return=d,x;case Ji:var S=x._init;return h(d,S(x._payload),_)}if(ua(x)||jo(x))return x=ns(x,d.mode,_,null),x.return=d,x;El(d,x)}return null}function u(d,x,_,S){var A=x!==null?x.key:null;if(typeof _=="string"&&_!==""||typeof _=="number")return A!==null?null:a(d,x,""+_,S);if(typeof _=="object"&&_!==null){switch(_.$$typeof){case fl:return _.key===A?l(d,x,_,S):null;case qs:return _.key===A?c(d,x,_,S):null;case Ji:return A=_._init,u(d,x,A(_._payload),S)}if(ua(_)||jo(_))return A!==null?null:f(d,x,_,S,null);El(d,_)}return null}function p(d,x,_,S,A){if(typeof S=="string"&&S!==""||typeof S=="number")return d=d.get(_)||null,a(x,d,""+S,A);if(typeof S=="object"&&S!==null){switch(S.$$typeof){case fl:return d=d.get(S.key===null?_:S.key)||null,l(x,d,S,A);case qs:return d=d.get(S.key===null?_:S.key)||null,c(x,d,S,A);case Ji:var E=S._init;return p(d,x,_,E(S._payload),A)}if(ua(S)||jo(S))return d=d.get(_)||null,f(x,d,S,A,null);El(x,S)}return null}function v(d,x,_,S){for(var A=null,E=null,y=x,D=x=0,M=null;y!==null&&D<_.length;D++){y.index>D?(M=y,y=null):M=y.sibling;var T=u(d,y,_[D],S);if(T===null){y===null&&(y=M);break}t&&y&&T.alternate===null&&e(d,y),x=s(T,x,D),E===null?A=T:E.sibling=T,E=T,y=M}if(D===_.length)return n(d,y),ft&&Xr(d,D),A;if(y===null){for(;D<_.length;D++)y=h(d,_[D],S),y!==null&&(x=s(y,x,D),E===null?A=y:E.sibling=y,E=y);return ft&&Xr(d,D),A}for(y=i(d,y);D<_.length;D++)M=p(y,d,D,_[D],S),M!==null&&(t&&M.alternate!==null&&y.delete(M.key===null?D:M.key),x=s(M,x,D),E===null?A=M:E.sibling=M,E=M);return t&&y.forEach(function(H){return e(d,H)}),ft&&Xr(d,D),A}function g(d,x,_,S){var A=jo(_);if(typeof A!="function")throw Error(ce(150));if(_=A.call(_),_==null)throw Error(ce(151));for(var E=A=null,y=x,D=x=0,M=null,T=_.next();y!==null&&!T.done;D++,T=_.next()){y.index>D?(M=y,y=null):M=y.sibling;var H=u(d,y,T.value,S);if(H===null){y===null&&(y=M);break}t&&y&&H.alternate===null&&e(d,y),x=s(H,x,D),E===null?A=H:E.sibling=H,E=H,y=M}if(T.done)return n(d,y),ft&&Xr(d,D),A;if(y===null){for(;!T.done;D++,T=_.next())T=h(d,T.value,S),T!==null&&(x=s(T,x,D),E===null?A=T:E.sibling=T,E=T);return ft&&Xr(d,D),A}for(y=i(d,y);!T.done;D++,T=_.next())T=p(y,d,D,T.value,S),T!==null&&(t&&T.alternate!==null&&y.delete(T.key===null?D:T.key),x=s(T,x,D),E===null?A=T:E.sibling=T,E=T);return t&&y.forEach(function(F){return e(d,F)}),ft&&Xr(d,D),A}function m(d,x,_,S){if(typeof _=="object"&&_!==null&&_.type===Ks&&_.key===null&&(_=_.props.children),typeof _=="object"&&_!==null){switch(_.$$typeof){case fl:e:{for(var A=_.key,E=x;E!==null;){if(E.key===A){if(A=_.type,A===Ks){if(E.tag===7){n(d,E.sibling),x=r(E,_.props.children),x.return=d,d=x;break e}}else if(E.elementType===A||typeof A=="object"&&A!==null&&A.$$typeof===Ji&&eg(A)===E.type){n(d,E.sibling),x=r(E,_.props),x.ref=Ko(d,E,_),x.return=d,d=x;break e}n(d,E);break}else e(d,E);E=E.sibling}_.type===Ks?(x=ns(_.props.children,d.mode,S,_.key),x.return=d,d=x):(S=_c(_.type,_.key,_.props,null,d.mode,S),S.ref=Ko(d,x,_),S.return=d,d=S)}return o(d);case qs:e:{for(E=_.key;x!==null;){if(x.key===E)if(x.tag===4&&x.stateNode.containerInfo===_.containerInfo&&x.stateNode.implementation===_.implementation){n(d,x.sibling),x=r(x,_.children||[]),x.return=d,d=x;break e}else{n(d,x);break}else e(d,x);x=x.sibling}x=Sf(_,d.mode,S),x.return=d,d=x}return o(d);case Ji:return E=_._init,m(d,x,E(_._payload),S)}if(ua(_))return v(d,x,_,S);if(jo(_))return g(d,x,_,S);El(d,_)}return typeof _=="string"&&_!==""||typeof _=="number"?(_=""+_,x!==null&&x.tag===6?(n(d,x.sibling),x=r(x,_),x.return=d,d=x):(n(d,x),x=yf(_,d.mode,S),x.return=d,d=x),o(d)):n(d,x)}return m}var Ao=cx(!0),ux=cx(!1),kc=Lr(null),zc=null,ro=null,ap=null;function lp(){ap=ro=zc=null}function cp(t){var e=kc.current;ut(kc),t._currentValue=e}function Zd(t,e,n){for(;t!==null;){var i=t.alternate;if((t.childLanes&e)!==e?(t.childLanes|=e,i!==null&&(i.childLanes|=e)):i!==null&&(i.childLanes&e)!==e&&(i.childLanes|=e),t===n)break;t=t.return}}function mo(t,e){zc=t,ap=ro=null,t=t.dependencies,t!==null&&t.firstContext!==null&&(t.lanes&e&&(ln=!0),t.firstContext=null)}function On(t){var e=t._currentValue;if(ap!==t)if(t={context:t,memoizedValue:e,next:null},ro===null){if(zc===null)throw Error(ce(308));ro=t,zc.dependencies={lanes:0,firstContext:t}}else ro=ro.next=t;return e}var Jr=null;function up(t){Jr===null?Jr=[t]:Jr.push(t)}function fx(t,e,n,i){var r=e.interleaved;return r===null?(n.next=n,up(e)):(n.next=r.next,r.next=n),e.interleaved=n,Fi(t,i)}function Fi(t,e){t.lanes|=e;var n=t.alternate;for(n!==null&&(n.lanes|=e),n=t,t=t.return;t!==null;)t.childLanes|=e,n=t.alternate,n!==null&&(n.childLanes|=e),n=t,t=t.return;return n.tag===3?n.stateNode:null}var er=!1;function fp(t){t.updateQueue={baseState:t.memoizedState,firstBaseUpdate:null,lastBaseUpdate:null,shared:{pending:null,interleaved:null,lanes:0},effects:null}}function dx(t,e){t=t.updateQueue,e.updateQueue===t&&(e.updateQueue={baseState:t.baseState,firstBaseUpdate:t.firstBaseUpdate,lastBaseUpdate:t.lastBaseUpdate,shared:t.shared,effects:t.effects})}function Li(t,e){return{eventTime:t,lane:e,tag:0,payload:null,callback:null,next:null}}function pr(t,e,n){var i=t.updateQueue;if(i===null)return null;if(i=i.shared,Je&2){var r=i.pending;return r===null?e.next=e:(e.next=r.next,r.next=e),i.pending=e,Fi(t,n)}return r=i.interleaved,r===null?(e.next=e,up(i)):(e.next=r.next,r.next=e),i.interleaved=e,Fi(t,n)}function dc(t,e,n){if(e=e.updateQueue,e!==null&&(e=e.shared,(n&4194240)!==0)){var i=e.lanes;i&=t.pendingLanes,n|=i,e.lanes=n,Kh(t,n)}}function tg(t,e){var n=t.updateQueue,i=t.alternate;if(i!==null&&(i=i.updateQueue,n===i)){var r=null,s=null;if(n=n.firstBaseUpdate,n!==null){do{var o={eventTime:n.eventTime,lane:n.lane,tag:n.tag,payload:n.payload,callback:n.callback,next:null};s===null?r=s=o:s=s.next=o,n=n.next}while(n!==null);s===null?r=s=e:s=s.next=e}else r=s=e;n={baseState:i.baseState,firstBaseUpdate:r,lastBaseUpdate:s,shared:i.shared,effects:i.effects},t.updateQueue=n;return}t=n.lastBaseUpdate,t===null?n.firstBaseUpdate=e:t.next=e,n.lastBaseUpdate=e}function Bc(t,e,n,i){var r=t.updateQueue;er=!1;var s=r.firstBaseUpdate,o=r.lastBaseUpdate,a=r.shared.pending;if(a!==null){r.shared.pending=null;var l=a,c=l.next;l.next=null,o===null?s=c:o.next=c,o=l;var f=t.alternate;f!==null&&(f=f.updateQueue,a=f.lastBaseUpdate,a!==o&&(a===null?f.firstBaseUpdate=c:a.next=c,f.lastBaseUpdate=l))}if(s!==null){var h=r.baseState;o=0,f=c=l=null,a=s;do{var u=a.lane,p=a.eventTime;if((i&u)===u){f!==null&&(f=f.next={eventTime:p,lane:0,tag:a.tag,payload:a.payload,callback:a.callback,next:null});e:{var v=t,g=a;switch(u=e,p=n,g.tag){case 1:if(v=g.payload,typeof v=="function"){h=v.call(p,h,u);break e}h=v;break e;case 3:v.flags=v.flags&-65537|128;case 0:if(v=g.payload,u=typeof v=="function"?v.call(p,h,u):v,u==null)break e;h=gt({},h,u);break e;case 2:er=!0}}a.callback!==null&&a.lane!==0&&(t.flags|=64,u=r.effects,u===null?r.effects=[a]:u.push(a))}else p={eventTime:p,lane:u,tag:a.tag,payload:a.payload,callback:a.callback,next:null},f===null?(c=f=p,l=h):f=f.next=p,o|=u;if(a=a.next,a===null){if(a=r.shared.pending,a===null)break;u=a,a=u.next,u.next=null,r.lastBaseUpdate=u,r.shared.pending=null}}while(!0);if(f===null&&(l=h),r.baseState=l,r.firstBaseUpdate=c,r.lastBaseUpdate=f,e=r.shared.interleaved,e!==null){r=e;do o|=r.lane,r=r.next;while(r!==e)}else s===null&&(r.shared.lanes=0);ds|=o,t.lanes=o,t.memoizedState=h}}function ng(t,e,n){if(t=e.effects,e.effects=null,t!==null)for(e=0;e<t.length;e++){var i=t[e],r=i.callback;if(r!==null){if(i.callback=null,i=n,typeof r!="function")throw Error(ce(191,r));r.call(i)}}}var tl={},fi=Lr(tl),ka=Lr(tl),za=Lr(tl);function es(t){if(t===tl)throw Error(ce(174));return t}function dp(t,e){switch(at(za,e),at(ka,t),at(fi,tl),t=e.nodeType,t){case 9:case 11:e=(e=e.documentElement)?e.namespaceURI:Ld(null,"");break;default:t=t===8?e.parentNode:e,e=t.namespaceURI||null,t=t.tagName,e=Ld(e,t)}ut(fi),at(fi,e)}function bo(){ut(fi),ut(ka),ut(za)}function hx(t){es(za.current);var e=es(fi.current),n=Ld(e,t.type);e!==n&&(at(ka,t),at(fi,n))}function hp(t){ka.current===t&&(ut(fi),ut(ka))}var pt=Lr(0);function Hc(t){for(var e=t;e!==null;){if(e.tag===13){var n=e.memoizedState;if(n!==null&&(n=n.dehydrated,n===null||n.data==="$?"||n.data==="$!"))return e}else if(e.tag===19&&e.memoizedProps.revealOrder!==void 0){if(e.flags&128)return e}else if(e.child!==null){e.child.return=e,e=e.child;continue}if(e===t)break;for(;e.sibling===null;){if(e.return===null||e.return===t)return null;e=e.return}e.sibling.return=e.return,e=e.sibling}return null}var pf=[];function pp(){for(var t=0;t<pf.length;t++)pf[t]._workInProgressVersionPrimary=null;pf.length=0}var hc=Hi.ReactCurrentDispatcher,mf=Hi.ReactCurrentBatchConfig,fs=0,mt=null,wt=null,Lt=null,Gc=!1,Sa=!1,Ba=0,bw=0;function Bt(){throw Error(ce(321))}function mp(t,e){if(e===null)return!1;for(var n=0;n<e.length&&n<t.length;n++)if(!Qn(t[n],e[n]))return!1;return!0}function gp(t,e,n,i,r,s){if(fs=s,mt=e,e.memoizedState=null,e.updateQueue=null,e.lanes=0,hc.current=t===null||t.memoizedState===null?Lw:Nw,t=n(i,r),Sa){s=0;do{if(Sa=!1,Ba=0,25<=s)throw Error(ce(301));s+=1,Lt=wt=null,e.updateQueue=null,hc.current=Dw,t=n(i,r)}while(Sa)}if(hc.current=Vc,e=wt!==null&&wt.next!==null,fs=0,Lt=wt=mt=null,Gc=!1,e)throw Error(ce(300));return t}function vp(){var t=Ba!==0;return Ba=0,t}function ri(){var t={memoizedState:null,baseState:null,baseQueue:null,queue:null,next:null};return Lt===null?mt.memoizedState=Lt=t:Lt=Lt.next=t,Lt}function Fn(){if(wt===null){var t=mt.alternate;t=t!==null?t.memoizedState:null}else t=wt.next;var e=Lt===null?mt.memoizedState:Lt.next;if(e!==null)Lt=e,wt=t;else{if(t===null)throw Error(ce(310));wt=t,t={memoizedState:wt.memoizedState,baseState:wt.baseState,baseQueue:wt.baseQueue,queue:wt.queue,next:null},Lt===null?mt.memoizedState=Lt=t:Lt=Lt.next=t}return Lt}function Ha(t,e){return typeof e=="function"?e(t):e}function gf(t){var e=Fn(),n=e.queue;if(n===null)throw Error(ce(311));n.lastRenderedReducer=t;var i=wt,r=i.baseQueue,s=n.pending;if(s!==null){if(r!==null){var o=r.next;r.next=s.next,s.next=o}i.baseQueue=r=s,n.pending=null}if(r!==null){s=r.next,i=i.baseState;var a=o=null,l=null,c=s;do{var f=c.lane;if((fs&f)===f)l!==null&&(l=l.next={lane:0,action:c.action,hasEagerState:c.hasEagerState,eagerState:c.eagerState,next:null}),i=c.hasEagerState?c.eagerState:t(i,c.action);else{var h={lane:f,action:c.action,hasEagerState:c.hasEagerState,eagerState:c.eagerState,next:null};l===null?(a=l=h,o=i):l=l.next=h,mt.lanes|=f,ds|=f}c=c.next}while(c!==null&&c!==s);l===null?o=i:l.next=a,Qn(i,e.memoizedState)||(ln=!0),e.memoizedState=i,e.baseState=o,e.baseQueue=l,n.lastRenderedState=i}if(t=n.interleaved,t!==null){r=t;do s=r.lane,mt.lanes|=s,ds|=s,r=r.next;while(r!==t)}else r===null&&(n.lanes=0);return[e.memoizedState,n.dispatch]}function vf(t){var e=Fn(),n=e.queue;if(n===null)throw Error(ce(311));n.lastRenderedReducer=t;var i=n.dispatch,r=n.pending,s=e.memoizedState;if(r!==null){n.pending=null;var o=r=r.next;do s=t(s,o.action),o=o.next;while(o!==r);Qn(s,e.memoizedState)||(ln=!0),e.memoizedState=s,e.baseQueue===null&&(e.baseState=s),n.lastRenderedState=s}return[s,i]}function px(){}function mx(t,e){var n=mt,i=Fn(),r=e(),s=!Qn(i.memoizedState,r);if(s&&(i.memoizedState=r,ln=!0),i=i.queue,_p(_x.bind(null,n,i,t),[t]),i.getSnapshot!==e||s||Lt!==null&&Lt.memoizedState.tag&1){if(n.flags|=2048,Ga(9,vx.bind(null,n,i,r,e),void 0,null),It===null)throw Error(ce(349));fs&30||gx(n,e,r)}return r}function gx(t,e,n){t.flags|=16384,t={getSnapshot:e,value:n},e=mt.updateQueue,e===null?(e={lastEffect:null,stores:null},mt.updateQueue=e,e.stores=[t]):(n=e.stores,n===null?e.stores=[t]:n.push(t))}function vx(t,e,n,i){e.value=n,e.getSnapshot=i,xx(e)&&yx(t)}function _x(t,e,n){return n(function(){xx(e)&&yx(t)})}function xx(t){var e=t.getSnapshot;t=t.value;try{var n=e();return!Qn(t,n)}catch{return!0}}function yx(t){var e=Fi(t,1);e!==null&&qn(e,t,1,-1)}function ig(t){var e=ri();return typeof t=="function"&&(t=t()),e.memoizedState=e.baseState=t,t={pending:null,interleaved:null,lanes:0,dispatch:null,lastRenderedReducer:Ha,lastRenderedState:t},e.queue=t,t=t.dispatch=Pw.bind(null,mt,t),[e.memoizedState,t]}function Ga(t,e,n,i){return t={tag:t,create:e,destroy:n,deps:i,next:null},e=mt.updateQueue,e===null?(e={lastEffect:null,stores:null},mt.updateQueue=e,e.lastEffect=t.next=t):(n=e.lastEffect,n===null?e.lastEffect=t.next=t:(i=n.next,n.next=t,t.next=i,e.lastEffect=t)),t}function Sx(){return Fn().memoizedState}function pc(t,e,n,i){var r=ri();mt.flags|=t,r.memoizedState=Ga(1|e,n,void 0,i===void 0?null:i)}function xu(t,e,n,i){var r=Fn();i=i===void 0?null:i;var s=void 0;if(wt!==null){var o=wt.memoizedState;if(s=o.destroy,i!==null&&mp(i,o.deps)){r.memoizedState=Ga(e,n,s,i);return}}mt.flags|=t,r.memoizedState=Ga(1|e,n,s,i)}function rg(t,e){return pc(8390656,8,t,e)}function _p(t,e){return xu(2048,8,t,e)}function Ex(t,e){return xu(4,2,t,e)}function Mx(t,e){return xu(4,4,t,e)}function wx(t,e){if(typeof e=="function")return t=t(),e(t),function(){e(null)};if(e!=null)return t=t(),e.current=t,function(){e.current=null}}function Tx(t,e,n){return n=n!=null?n.concat([t]):null,xu(4,4,wx.bind(null,e,t),n)}function xp(){}function Ax(t,e){var n=Fn();e=e===void 0?null:e;var i=n.memoizedState;return i!==null&&e!==null&&mp(e,i[1])?i[0]:(n.memoizedState=[t,e],t)}function bx(t,e){var n=Fn();e=e===void 0?null:e;var i=n.memoizedState;return i!==null&&e!==null&&mp(e,i[1])?i[0]:(t=t(),n.memoizedState=[t,e],t)}function Cx(t,e,n){return fs&21?(Qn(n,e)||(n=D0(),mt.lanes|=n,ds|=n,t.baseState=!0),e):(t.baseState&&(t.baseState=!1,ln=!0),t.memoizedState=n)}function Cw(t,e){var n=rt;rt=n!==0&&4>n?n:4,t(!0);var i=mf.transition;mf.transition={};try{t(!1),e()}finally{rt=n,mf.transition=i}}function Rx(){return Fn().memoizedState}function Rw(t,e,n){var i=gr(t);if(n={lane:i,action:n,hasEagerState:!1,eagerState:null,next:null},Px(t))Lx(e,n);else if(n=fx(t,e,n,i),n!==null){var r=Qt();qn(n,t,i,r),Nx(n,e,i)}}function Pw(t,e,n){var i=gr(t),r={lane:i,action:n,hasEagerState:!1,eagerState:null,next:null};if(Px(t))Lx(e,r);else{var s=t.alternate;if(t.lanes===0&&(s===null||s.lanes===0)&&(s=e.lastRenderedReducer,s!==null))try{var o=e.lastRenderedState,a=s(o,n);if(r.hasEagerState=!0,r.eagerState=a,Qn(a,o)){var l=e.interleaved;l===null?(r.next=r,up(e)):(r.next=l.next,l.next=r),e.interleaved=r;return}}catch{}finally{}n=fx(t,e,r,i),n!==null&&(r=Qt(),qn(n,t,i,r),Nx(n,e,i))}}function Px(t){var e=t.alternate;return t===mt||e!==null&&e===mt}function Lx(t,e){Sa=Gc=!0;var n=t.pending;n===null?e.next=e:(e.next=n.next,n.next=e),t.pending=e}function Nx(t,e,n){if(n&4194240){var i=e.lanes;i&=t.pendingLanes,n|=i,e.lanes=n,Kh(t,n)}}var Vc={readContext:On,useCallback:Bt,useContext:Bt,useEffect:Bt,useImperativeHandle:Bt,useInsertionEffect:Bt,useLayoutEffect:Bt,useMemo:Bt,useReducer:Bt,useRef:Bt,useState:Bt,useDebugValue:Bt,useDeferredValue:Bt,useTransition:Bt,useMutableSource:Bt,useSyncExternalStore:Bt,useId:Bt,unstable_isNewReconciler:!1},Lw={readContext:On,useCallback:function(t,e){return ri().memoizedState=[t,e===void 0?null:e],t},useContext:On,useEffect:rg,useImperativeHandle:function(t,e,n){return n=n!=null?n.concat([t]):null,pc(4194308,4,wx.bind(null,e,t),n)},useLayoutEffect:function(t,e){return pc(4194308,4,t,e)},useInsertionEffect:function(t,e){return pc(4,2,t,e)},useMemo:function(t,e){var n=ri();return e=e===void 0?null:e,t=t(),n.memoizedState=[t,e],t},useReducer:function(t,e,n){var i=ri();return e=n!==void 0?n(e):e,i.memoizedState=i.baseState=e,t={pending:null,interleaved:null,lanes:0,dispatch:null,lastRenderedReducer:t,lastRenderedState:e},i.queue=t,t=t.dispatch=Rw.bind(null,mt,t),[i.memoizedState,t]},useRef:function(t){var e=ri();return t={current:t},e.memoizedState=t},useState:ig,useDebugValue:xp,useDeferredValue:function(t){return ri().memoizedState=t},useTransition:function(){var t=ig(!1),e=t[0];return t=Cw.bind(null,t[1]),ri().memoizedState=t,[e,t]},useMutableSource:function(){},useSyncExternalStore:function(t,e,n){var i=mt,r=ri();if(ft){if(n===void 0)throw Error(ce(407));n=n()}else{if(n=e(),It===null)throw Error(ce(349));fs&30||gx(i,e,n)}r.memoizedState=n;var s={value:n,getSnapshot:e};return r.queue=s,rg(_x.bind(null,i,s,t),[t]),i.flags|=2048,Ga(9,vx.bind(null,i,s,n,e),void 0,null),n},useId:function(){var t=ri(),e=It.identifierPrefix;if(ft){var n=Ci,i=bi;n=(i&~(1<<32-Yn(i)-1)).toString(32)+n,e=":"+e+"R"+n,n=Ba++,0<n&&(e+="H"+n.toString(32)),e+=":"}else n=bw++,e=":"+e+"r"+n.toString(32)+":";return t.memoizedState=e},unstable_isNewReconciler:!1},Nw={readContext:On,useCallback:Ax,useContext:On,useEffect:_p,useImperativeHandle:Tx,useInsertionEffect:Ex,useLayoutEffect:Mx,useMemo:bx,useReducer:gf,useRef:Sx,useState:function(){return gf(Ha)},useDebugValue:xp,useDeferredValue:function(t){var e=Fn();return Cx(e,wt.memoizedState,t)},useTransition:function(){var t=gf(Ha)[0],e=Fn().memoizedState;return[t,e]},useMutableSource:px,useSyncExternalStore:mx,useId:Rx,unstable_isNewReconciler:!1},Dw={readContext:On,useCallback:Ax,useContext:On,useEffect:_p,useImperativeHandle:Tx,useInsertionEffect:Ex,useLayoutEffect:Mx,useMemo:bx,useReducer:vf,useRef:Sx,useState:function(){return vf(Ha)},useDebugValue:xp,useDeferredValue:function(t){var e=Fn();return wt===null?e.memoizedState=t:Cx(e,wt.memoizedState,t)},useTransition:function(){var t=vf(Ha)[0],e=Fn().memoizedState;return[t,e]},useMutableSource:px,useSyncExternalStore:mx,useId:Rx,unstable_isNewReconciler:!1};function Gn(t,e){if(t&&t.defaultProps){e=gt({},e),t=t.defaultProps;for(var n in t)e[n]===void 0&&(e[n]=t[n]);return e}return e}function Qd(t,e,n,i){e=t.memoizedState,n=n(i,e),n=n==null?e:gt({},e,n),t.memoizedState=n,t.lanes===0&&(t.updateQueue.baseState=n)}var yu={isMounted:function(t){return(t=t._reactInternals)?Ss(t)===t:!1},enqueueSetState:function(t,e,n){t=t._reactInternals;var i=Qt(),r=gr(t),s=Li(i,r);s.payload=e,n!=null&&(s.callback=n),e=pr(t,s,r),e!==null&&(qn(e,t,r,i),dc(e,t,r))},enqueueReplaceState:function(t,e,n){t=t._reactInternals;var i=Qt(),r=gr(t),s=Li(i,r);s.tag=1,s.payload=e,n!=null&&(s.callback=n),e=pr(t,s,r),e!==null&&(qn(e,t,r,i),dc(e,t,r))},enqueueForceUpdate:function(t,e){t=t._reactInternals;var n=Qt(),i=gr(t),r=Li(n,i);r.tag=2,e!=null&&(r.callback=e),e=pr(t,r,i),e!==null&&(qn(e,t,i,n),dc(e,t,i))}};function sg(t,e,n,i,r,s,o){return t=t.stateNode,typeof t.shouldComponentUpdate=="function"?t.shouldComponentUpdate(i,s,o):e.prototype&&e.prototype.isPureReactComponent?!Ia(n,i)||!Ia(r,s):!0}function Dx(t,e,n){var i=!1,r=wr,s=e.contextType;return typeof s=="object"&&s!==null?s=On(s):(r=un(e)?cs:jt.current,i=e.contextTypes,s=(i=i!=null)?wo(t,r):wr),e=new e(n,s),t.memoizedState=e.state!==null&&e.state!==void 0?e.state:null,e.updater=yu,t.stateNode=e,e._reactInternals=t,i&&(t=t.stateNode,t.__reactInternalMemoizedUnmaskedChildContext=r,t.__reactInternalMemoizedMaskedChildContext=s),e}function og(t,e,n,i){t=e.state,typeof e.componentWillReceiveProps=="function"&&e.componentWillReceiveProps(n,i),typeof e.UNSAFE_componentWillReceiveProps=="function"&&e.UNSAFE_componentWillReceiveProps(n,i),e.state!==t&&yu.enqueueReplaceState(e,e.state,null)}function Jd(t,e,n,i){var r=t.stateNode;r.props=n,r.state=t.memoizedState,r.refs={},fp(t);var s=e.contextType;typeof s=="object"&&s!==null?r.context=On(s):(s=un(e)?cs:jt.current,r.context=wo(t,s)),r.state=t.memoizedState,s=e.getDerivedStateFromProps,typeof s=="function"&&(Qd(t,e,s,n),r.state=t.memoizedState),typeof e.getDerivedStateFromProps=="function"||typeof r.getSnapshotBeforeUpdate=="function"||typeof r.UNSAFE_componentWillMount!="function"&&typeof r.componentWillMount!="function"||(e=r.state,typeof r.componentWillMount=="function"&&r.componentWillMount(),typeof r.UNSAFE_componentWillMount=="function"&&r.UNSAFE_componentWillMount(),e!==r.state&&yu.enqueueReplaceState(r,r.state,null),Bc(t,n,r,i),r.state=t.memoizedState),typeof r.componentDidMount=="function"&&(t.flags|=4194308)}function Co(t,e){try{var n="",i=e;do n+=aM(i),i=i.return;while(i);var r=n}catch(s){r=`
Error generating stack: `+s.message+`
`+s.stack}return{value:t,source:e,stack:r,digest:null}}function _f(t,e,n){return{value:t,source:null,stack:n??null,digest:e??null}}function eh(t,e){try{console.error(e.value)}catch(n){setTimeout(function(){throw n})}}var Iw=typeof WeakMap=="function"?WeakMap:Map;function Ix(t,e,n){n=Li(-1,n),n.tag=3,n.payload={element:null};var i=e.value;return n.callback=function(){jc||(jc=!0,uh=i),eh(t,e)},n}function Ux(t,e,n){n=Li(-1,n),n.tag=3;var i=t.type.getDerivedStateFromError;if(typeof i=="function"){var r=e.value;n.payload=function(){return i(r)},n.callback=function(){eh(t,e)}}var s=t.stateNode;return s!==null&&typeof s.componentDidCatch=="function"&&(n.callback=function(){eh(t,e),typeof i!="function"&&(mr===null?mr=new Set([this]):mr.add(this));var o=e.stack;this.componentDidCatch(e.value,{componentStack:o!==null?o:""})}),n}function ag(t,e,n){var i=t.pingCache;if(i===null){i=t.pingCache=new Iw;var r=new Set;i.set(e,r)}else r=i.get(e),r===void 0&&(r=new Set,i.set(e,r));r.has(n)||(r.add(n),t=Yw.bind(null,t,e,n),e.then(t,t))}function lg(t){do{var e;if((e=t.tag===13)&&(e=t.memoizedState,e=e!==null?e.dehydrated!==null:!0),e)return t;t=t.return}while(t!==null);return null}function cg(t,e,n,i,r){return t.mode&1?(t.flags|=65536,t.lanes=r,t):(t===e?t.flags|=65536:(t.flags|=128,n.flags|=131072,n.flags&=-52805,n.tag===1&&(n.alternate===null?n.tag=17:(e=Li(-1,1),e.tag=2,pr(n,e,1))),n.lanes|=1),t)}var Uw=Hi.ReactCurrentOwner,ln=!1;function qt(t,e,n,i){e.child=t===null?ux(e,null,n,i):Ao(e,t.child,n,i)}function ug(t,e,n,i,r){n=n.render;var s=e.ref;return mo(e,r),i=gp(t,e,n,i,s,r),n=vp(),t!==null&&!ln?(e.updateQueue=t.updateQueue,e.flags&=-2053,t.lanes&=~r,ki(t,e,r)):(ft&&n&&rp(e),e.flags|=1,qt(t,e,i,r),e.child)}function fg(t,e,n,i,r){if(t===null){var s=n.type;return typeof s=="function"&&!bp(s)&&s.defaultProps===void 0&&n.compare===null&&n.defaultProps===void 0?(e.tag=15,e.type=s,Ox(t,e,s,i,r)):(t=_c(n.type,null,i,e,e.mode,r),t.ref=e.ref,t.return=e,e.child=t)}if(s=t.child,!(t.lanes&r)){var o=s.memoizedProps;if(n=n.compare,n=n!==null?n:Ia,n(o,i)&&t.ref===e.ref)return ki(t,e,r)}return e.flags|=1,t=vr(s,i),t.ref=e.ref,t.return=e,e.child=t}function Ox(t,e,n,i,r){if(t!==null){var s=t.memoizedProps;if(Ia(s,i)&&t.ref===e.ref)if(ln=!1,e.pendingProps=i=s,(t.lanes&r)!==0)t.flags&131072&&(ln=!0);else return e.lanes=t.lanes,ki(t,e,r)}return th(t,e,n,i,r)}function Fx(t,e,n){var i=e.pendingProps,r=i.children,s=t!==null?t.memoizedState:null;if(i.mode==="hidden")if(!(e.mode&1))e.memoizedState={baseLanes:0,cachePool:null,transitions:null},at(oo,vn),vn|=n;else{if(!(n&1073741824))return t=s!==null?s.baseLanes|n:n,e.lanes=e.childLanes=1073741824,e.memoizedState={baseLanes:t,cachePool:null,transitions:null},e.updateQueue=null,at(oo,vn),vn|=t,null;e.memoizedState={baseLanes:0,cachePool:null,transitions:null},i=s!==null?s.baseLanes:n,at(oo,vn),vn|=i}else s!==null?(i=s.baseLanes|n,e.memoizedState=null):i=n,at(oo,vn),vn|=i;return qt(t,e,r,n),e.child}function kx(t,e){var n=e.ref;(t===null&&n!==null||t!==null&&t.ref!==n)&&(e.flags|=512,e.flags|=2097152)}function th(t,e,n,i,r){var s=un(n)?cs:jt.current;return s=wo(e,s),mo(e,r),n=gp(t,e,n,i,s,r),i=vp(),t!==null&&!ln?(e.updateQueue=t.updateQueue,e.flags&=-2053,t.lanes&=~r,ki(t,e,r)):(ft&&i&&rp(e),e.flags|=1,qt(t,e,n,r),e.child)}function dg(t,e,n,i,r){if(un(n)){var s=!0;Uc(e)}else s=!1;if(mo(e,r),e.stateNode===null)mc(t,e),Dx(e,n,i),Jd(e,n,i,r),i=!0;else if(t===null){var o=e.stateNode,a=e.memoizedProps;o.props=a;var l=o.context,c=n.contextType;typeof c=="object"&&c!==null?c=On(c):(c=un(n)?cs:jt.current,c=wo(e,c));var f=n.getDerivedStateFromProps,h=typeof f=="function"||typeof o.getSnapshotBeforeUpdate=="function";h||typeof o.UNSAFE_componentWillReceiveProps!="function"&&typeof o.componentWillReceiveProps!="function"||(a!==i||l!==c)&&og(e,o,i,c),er=!1;var u=e.memoizedState;o.state=u,Bc(e,i,o,r),l=e.memoizedState,a!==i||u!==l||cn.current||er?(typeof f=="function"&&(Qd(e,n,f,i),l=e.memoizedState),(a=er||sg(e,n,a,i,u,l,c))?(h||typeof o.UNSAFE_componentWillMount!="function"&&typeof o.componentWillMount!="function"||(typeof o.componentWillMount=="function"&&o.componentWillMount(),typeof o.UNSAFE_componentWillMount=="function"&&o.UNSAFE_componentWillMount()),typeof o.componentDidMount=="function"&&(e.flags|=4194308)):(typeof o.componentDidMount=="function"&&(e.flags|=4194308),e.memoizedProps=i,e.memoizedState=l),o.props=i,o.state=l,o.context=c,i=a):(typeof o.componentDidMount=="function"&&(e.flags|=4194308),i=!1)}else{o=e.stateNode,dx(t,e),a=e.memoizedProps,c=e.type===e.elementType?a:Gn(e.type,a),o.props=c,h=e.pendingProps,u=o.context,l=n.contextType,typeof l=="object"&&l!==null?l=On(l):(l=un(n)?cs:jt.current,l=wo(e,l));var p=n.getDerivedStateFromProps;(f=typeof p=="function"||typeof o.getSnapshotBeforeUpdate=="function")||typeof o.UNSAFE_componentWillReceiveProps!="function"&&typeof o.componentWillReceiveProps!="function"||(a!==h||u!==l)&&og(e,o,i,l),er=!1,u=e.memoizedState,o.state=u,Bc(e,i,o,r);var v=e.memoizedState;a!==h||u!==v||cn.current||er?(typeof p=="function"&&(Qd(e,n,p,i),v=e.memoizedState),(c=er||sg(e,n,c,i,u,v,l)||!1)?(f||typeof o.UNSAFE_componentWillUpdate!="function"&&typeof o.componentWillUpdate!="function"||(typeof o.componentWillUpdate=="function"&&o.componentWillUpdate(i,v,l),typeof o.UNSAFE_componentWillUpdate=="function"&&o.UNSAFE_componentWillUpdate(i,v,l)),typeof o.componentDidUpdate=="function"&&(e.flags|=4),typeof o.getSnapshotBeforeUpdate=="function"&&(e.flags|=1024)):(typeof o.componentDidUpdate!="function"||a===t.memoizedProps&&u===t.memoizedState||(e.flags|=4),typeof o.getSnapshotBeforeUpdate!="function"||a===t.memoizedProps&&u===t.memoizedState||(e.flags|=1024),e.memoizedProps=i,e.memoizedState=v),o.props=i,o.state=v,o.context=l,i=c):(typeof o.componentDidUpdate!="function"||a===t.memoizedProps&&u===t.memoizedState||(e.flags|=4),typeof o.getSnapshotBeforeUpdate!="function"||a===t.memoizedProps&&u===t.memoizedState||(e.flags|=1024),i=!1)}return nh(t,e,n,i,s,r)}function nh(t,e,n,i,r,s){kx(t,e);var o=(e.flags&128)!==0;if(!i&&!o)return r&&Zm(e,n,!1),ki(t,e,s);i=e.stateNode,Uw.current=e;var a=o&&typeof n.getDerivedStateFromError!="function"?null:i.render();return e.flags|=1,t!==null&&o?(e.child=Ao(e,t.child,null,s),e.child=Ao(e,null,a,s)):qt(t,e,a,s),e.memoizedState=i.state,r&&Zm(e,n,!0),e.child}function zx(t){var e=t.stateNode;e.pendingContext?Km(t,e.pendingContext,e.pendingContext!==e.context):e.context&&Km(t,e.context,!1),dp(t,e.containerInfo)}function hg(t,e,n,i,r){return To(),op(r),e.flags|=256,qt(t,e,n,i),e.child}var ih={dehydrated:null,treeContext:null,retryLane:0};function rh(t){return{baseLanes:t,cachePool:null,transitions:null}}function Bx(t,e,n){var i=e.pendingProps,r=pt.current,s=!1,o=(e.flags&128)!==0,a;if((a=o)||(a=t!==null&&t.memoizedState===null?!1:(r&2)!==0),a?(s=!0,e.flags&=-129):(t===null||t.memoizedState!==null)&&(r|=1),at(pt,r&1),t===null)return Kd(e),t=e.memoizedState,t!==null&&(t=t.dehydrated,t!==null)?(e.mode&1?t.data==="$!"?e.lanes=8:e.lanes=1073741824:e.lanes=1,null):(o=i.children,t=i.fallback,s?(i=e.mode,s=e.child,o={mode:"hidden",children:o},!(i&1)&&s!==null?(s.childLanes=0,s.pendingProps=o):s=Mu(o,i,0,null),t=ns(t,i,n,null),s.return=e,t.return=e,s.sibling=t,e.child=s,e.child.memoizedState=rh(n),e.memoizedState=ih,t):yp(e,o));if(r=t.memoizedState,r!==null&&(a=r.dehydrated,a!==null))return Ow(t,e,o,i,a,r,n);if(s){s=i.fallback,o=e.mode,r=t.child,a=r.sibling;var l={mode:"hidden",children:i.children};return!(o&1)&&e.child!==r?(i=e.child,i.childLanes=0,i.pendingProps=l,e.deletions=null):(i=vr(r,l),i.subtreeFlags=r.subtreeFlags&14680064),a!==null?s=vr(a,s):(s=ns(s,o,n,null),s.flags|=2),s.return=e,i.return=e,i.sibling=s,e.child=i,i=s,s=e.child,o=t.child.memoizedState,o=o===null?rh(n):{baseLanes:o.baseLanes|n,cachePool:null,transitions:o.transitions},s.memoizedState=o,s.childLanes=t.childLanes&~n,e.memoizedState=ih,i}return s=t.child,t=s.sibling,i=vr(s,{mode:"visible",children:i.children}),!(e.mode&1)&&(i.lanes=n),i.return=e,i.sibling=null,t!==null&&(n=e.deletions,n===null?(e.deletions=[t],e.flags|=16):n.push(t)),e.child=i,e.memoizedState=null,i}function yp(t,e){return e=Mu({mode:"visible",children:e},t.mode,0,null),e.return=t,t.child=e}function Ml(t,e,n,i){return i!==null&&op(i),Ao(e,t.child,null,n),t=yp(e,e.pendingProps.children),t.flags|=2,e.memoizedState=null,t}function Ow(t,e,n,i,r,s,o){if(n)return e.flags&256?(e.flags&=-257,i=_f(Error(ce(422))),Ml(t,e,o,i)):e.memoizedState!==null?(e.child=t.child,e.flags|=128,null):(s=i.fallback,r=e.mode,i=Mu({mode:"visible",children:i.children},r,0,null),s=ns(s,r,o,null),s.flags|=2,i.return=e,s.return=e,i.sibling=s,e.child=i,e.mode&1&&Ao(e,t.child,null,o),e.child.memoizedState=rh(o),e.memoizedState=ih,s);if(!(e.mode&1))return Ml(t,e,o,null);if(r.data==="$!"){if(i=r.nextSibling&&r.nextSibling.dataset,i)var a=i.dgst;return i=a,s=Error(ce(419)),i=_f(s,i,void 0),Ml(t,e,o,i)}if(a=(o&t.childLanes)!==0,ln||a){if(i=It,i!==null){switch(o&-o){case 4:r=2;break;case 16:r=8;break;case 64:case 128:case 256:case 512:case 1024:case 2048:case 4096:case 8192:case 16384:case 32768:case 65536:case 131072:case 262144:case 524288:case 1048576:case 2097152:case 4194304:case 8388608:case 16777216:case 33554432:case 67108864:r=32;break;case 536870912:r=268435456;break;default:r=0}r=r&(i.suspendedLanes|o)?0:r,r!==0&&r!==s.retryLane&&(s.retryLane=r,Fi(t,r),qn(i,t,r,-1))}return Ap(),i=_f(Error(ce(421))),Ml(t,e,o,i)}return r.data==="$?"?(e.flags|=128,e.child=t.child,e=qw.bind(null,t),r._reactRetry=e,null):(t=s.treeContext,xn=hr(r.nextSibling),yn=e,ft=!0,Wn=null,t!==null&&(Rn[Pn++]=bi,Rn[Pn++]=Ci,Rn[Pn++]=us,bi=t.id,Ci=t.overflow,us=e),e=yp(e,i.children),e.flags|=4096,e)}function pg(t,e,n){t.lanes|=e;var i=t.alternate;i!==null&&(i.lanes|=e),Zd(t.return,e,n)}function xf(t,e,n,i,r){var s=t.memoizedState;s===null?t.memoizedState={isBackwards:e,rendering:null,renderingStartTime:0,last:i,tail:n,tailMode:r}:(s.isBackwards=e,s.rendering=null,s.renderingStartTime=0,s.last=i,s.tail=n,s.tailMode=r)}function Hx(t,e,n){var i=e.pendingProps,r=i.revealOrder,s=i.tail;if(qt(t,e,i.children,n),i=pt.current,i&2)i=i&1|2,e.flags|=128;else{if(t!==null&&t.flags&128)e:for(t=e.child;t!==null;){if(t.tag===13)t.memoizedState!==null&&pg(t,n,e);else if(t.tag===19)pg(t,n,e);else if(t.child!==null){t.child.return=t,t=t.child;continue}if(t===e)break e;for(;t.sibling===null;){if(t.return===null||t.return===e)break e;t=t.return}t.sibling.return=t.return,t=t.sibling}i&=1}if(at(pt,i),!(e.mode&1))e.memoizedState=null;else switch(r){case"forwards":for(n=e.child,r=null;n!==null;)t=n.alternate,t!==null&&Hc(t)===null&&(r=n),n=n.sibling;n=r,n===null?(r=e.child,e.child=null):(r=n.sibling,n.sibling=null),xf(e,!1,r,n,s);break;case"backwards":for(n=null,r=e.child,e.child=null;r!==null;){if(t=r.alternate,t!==null&&Hc(t)===null){e.child=r;break}t=r.sibling,r.sibling=n,n=r,r=t}xf(e,!0,n,null,s);break;case"together":xf(e,!1,null,null,void 0);break;default:e.memoizedState=null}return e.child}function mc(t,e){!(e.mode&1)&&t!==null&&(t.alternate=null,e.alternate=null,e.flags|=2)}function ki(t,e,n){if(t!==null&&(e.dependencies=t.dependencies),ds|=e.lanes,!(n&e.childLanes))return null;if(t!==null&&e.child!==t.child)throw Error(ce(153));if(e.child!==null){for(t=e.child,n=vr(t,t.pendingProps),e.child=n,n.return=e;t.sibling!==null;)t=t.sibling,n=n.sibling=vr(t,t.pendingProps),n.return=e;n.sibling=null}return e.child}function Fw(t,e,n){switch(e.tag){case 3:zx(e),To();break;case 5:hx(e);break;case 1:un(e.type)&&Uc(e);break;case 4:dp(e,e.stateNode.containerInfo);break;case 10:var i=e.type._context,r=e.memoizedProps.value;at(kc,i._currentValue),i._currentValue=r;break;case 13:if(i=e.memoizedState,i!==null)return i.dehydrated!==null?(at(pt,pt.current&1),e.flags|=128,null):n&e.child.childLanes?Bx(t,e,n):(at(pt,pt.current&1),t=ki(t,e,n),t!==null?t.sibling:null);at(pt,pt.current&1);break;case 19:if(i=(n&e.childLanes)!==0,t.flags&128){if(i)return Hx(t,e,n);e.flags|=128}if(r=e.memoizedState,r!==null&&(r.rendering=null,r.tail=null,r.lastEffect=null),at(pt,pt.current),i)break;return null;case 22:case 23:return e.lanes=0,Fx(t,e,n)}return ki(t,e,n)}var Gx,sh,Vx,Wx;Gx=function(t,e){for(var n=e.child;n!==null;){if(n.tag===5||n.tag===6)t.appendChild(n.stateNode);else if(n.tag!==4&&n.child!==null){n.child.return=n,n=n.child;continue}if(n===e)break;for(;n.sibling===null;){if(n.return===null||n.return===e)return;n=n.return}n.sibling.return=n.return,n=n.sibling}};sh=function(){};Vx=function(t,e,n,i){var r=t.memoizedProps;if(r!==i){t=e.stateNode,es(fi.current);var s=null;switch(n){case"input":r=bd(t,r),i=bd(t,i),s=[];break;case"select":r=gt({},r,{value:void 0}),i=gt({},i,{value:void 0}),s=[];break;case"textarea":r=Pd(t,r),i=Pd(t,i),s=[];break;default:typeof r.onClick!="function"&&typeof i.onClick=="function"&&(t.onclick=Dc)}Nd(n,i);var o;n=null;for(c in r)if(!i.hasOwnProperty(c)&&r.hasOwnProperty(c)&&r[c]!=null)if(c==="style"){var a=r[c];for(o in a)a.hasOwnProperty(o)&&(n||(n={}),n[o]="")}else c!=="dangerouslySetInnerHTML"&&c!=="children"&&c!=="suppressContentEditableWarning"&&c!=="suppressHydrationWarning"&&c!=="autoFocus"&&(ba.hasOwnProperty(c)?s||(s=[]):(s=s||[]).push(c,null));for(c in i){var l=i[c];if(a=r?.[c],i.hasOwnProperty(c)&&l!==a&&(l!=null||a!=null))if(c==="style")if(a){for(o in a)!a.hasOwnProperty(o)||l&&l.hasOwnProperty(o)||(n||(n={}),n[o]="");for(o in l)l.hasOwnProperty(o)&&a[o]!==l[o]&&(n||(n={}),n[o]=l[o])}else n||(s||(s=[]),s.push(c,n)),n=l;else c==="dangerouslySetInnerHTML"?(l=l?l.__html:void 0,a=a?a.__html:void 0,l!=null&&a!==l&&(s=s||[]).push(c,l)):c==="children"?typeof l!="string"&&typeof l!="number"||(s=s||[]).push(c,""+l):c!=="suppressContentEditableWarning"&&c!=="suppressHydrationWarning"&&(ba.hasOwnProperty(c)?(l!=null&&c==="onScroll"&&lt("scroll",t),s||a===l||(s=[])):(s=s||[]).push(c,l))}n&&(s=s||[]).push("style",n);var c=s;(e.updateQueue=c)&&(e.flags|=4)}};Wx=function(t,e,n,i){n!==i&&(e.flags|=4)};function Zo(t,e){if(!ft)switch(t.tailMode){case"hidden":e=t.tail;for(var n=null;e!==null;)e.alternate!==null&&(n=e),e=e.sibling;n===null?t.tail=null:n.sibling=null;break;case"collapsed":n=t.tail;for(var i=null;n!==null;)n.alternate!==null&&(i=n),n=n.sibling;i===null?e||t.tail===null?t.tail=null:t.tail.sibling=null:i.sibling=null}}function Ht(t){var e=t.alternate!==null&&t.alternate.child===t.child,n=0,i=0;if(e)for(var r=t.child;r!==null;)n|=r.lanes|r.childLanes,i|=r.subtreeFlags&14680064,i|=r.flags&14680064,r.return=t,r=r.sibling;else for(r=t.child;r!==null;)n|=r.lanes|r.childLanes,i|=r.subtreeFlags,i|=r.flags,r.return=t,r=r.sibling;return t.subtreeFlags|=i,t.childLanes=n,e}function kw(t,e,n){var i=e.pendingProps;switch(sp(e),e.tag){case 2:case 16:case 15:case 0:case 11:case 7:case 8:case 12:case 9:case 14:return Ht(e),null;case 1:return un(e.type)&&Ic(),Ht(e),null;case 3:return i=e.stateNode,bo(),ut(cn),ut(jt),pp(),i.pendingContext&&(i.context=i.pendingContext,i.pendingContext=null),(t===null||t.child===null)&&(Sl(e)?e.flags|=4:t===null||t.memoizedState.isDehydrated&&!(e.flags&256)||(e.flags|=1024,Wn!==null&&(hh(Wn),Wn=null))),sh(t,e),Ht(e),null;case 5:hp(e);var r=es(za.current);if(n=e.type,t!==null&&e.stateNode!=null)Vx(t,e,n,i,r),t.ref!==e.ref&&(e.flags|=512,e.flags|=2097152);else{if(!i){if(e.stateNode===null)throw Error(ce(166));return Ht(e),null}if(t=es(fi.current),Sl(e)){i=e.stateNode,n=e.type;var s=e.memoizedProps;switch(i[oi]=e,i[Fa]=s,t=(e.mode&1)!==0,n){case"dialog":lt("cancel",i),lt("close",i);break;case"iframe":case"object":case"embed":lt("load",i);break;case"video":case"audio":for(r=0;r<da.length;r++)lt(da[r],i);break;case"source":lt("error",i);break;case"img":case"image":case"link":lt("error",i),lt("load",i);break;case"details":lt("toggle",i);break;case"input":Mm(i,s),lt("invalid",i);break;case"select":i._wrapperState={wasMultiple:!!s.multiple},lt("invalid",i);break;case"textarea":Tm(i,s),lt("invalid",i)}Nd(n,s),r=null;for(var o in s)if(s.hasOwnProperty(o)){var a=s[o];o==="children"?typeof a=="string"?i.textContent!==a&&(s.suppressHydrationWarning!==!0&&yl(i.textContent,a,t),r=["children",a]):typeof a=="number"&&i.textContent!==""+a&&(s.suppressHydrationWarning!==!0&&yl(i.textContent,a,t),r=["children",""+a]):ba.hasOwnProperty(o)&&a!=null&&o==="onScroll"&&lt("scroll",i)}switch(n){case"input":dl(i),wm(i,s,!0);break;case"textarea":dl(i),Am(i);break;case"select":case"option":break;default:typeof s.onClick=="function"&&(i.onclick=Dc)}i=r,e.updateQueue=i,i!==null&&(e.flags|=4)}else{o=r.nodeType===9?r:r.ownerDocument,t==="http://www.w3.org/1999/xhtml"&&(t=_0(n)),t==="http://www.w3.org/1999/xhtml"?n==="script"?(t=o.createElement("div"),t.innerHTML="<script><\/script>",t=t.removeChild(t.firstChild)):typeof i.is=="string"?t=o.createElement(n,{is:i.is}):(t=o.createElement(n),n==="select"&&(o=t,i.multiple?o.multiple=!0:i.size&&(o.size=i.size))):t=o.createElementNS(t,n),t[oi]=e,t[Fa]=i,Gx(t,e,!1,!1),e.stateNode=t;e:{switch(o=Dd(n,i),n){case"dialog":lt("cancel",t),lt("close",t),r=i;break;case"iframe":case"object":case"embed":lt("load",t),r=i;break;case"video":case"audio":for(r=0;r<da.length;r++)lt(da[r],t);r=i;break;case"source":lt("error",t),r=i;break;case"img":case"image":case"link":lt("error",t),lt("load",t),r=i;break;case"details":lt("toggle",t),r=i;break;case"input":Mm(t,i),r=bd(t,i),lt("invalid",t);break;case"option":r=i;break;case"select":t._wrapperState={wasMultiple:!!i.multiple},r=gt({},i,{value:void 0}),lt("invalid",t);break;case"textarea":Tm(t,i),r=Pd(t,i),lt("invalid",t);break;default:r=i}Nd(n,r),a=r;for(s in a)if(a.hasOwnProperty(s)){var l=a[s];s==="style"?S0(t,l):s==="dangerouslySetInnerHTML"?(l=l?l.__html:void 0,l!=null&&x0(t,l)):s==="children"?typeof l=="string"?(n!=="textarea"||l!=="")&&Ca(t,l):typeof l=="number"&&Ca(t,""+l):s!=="suppressContentEditableWarning"&&s!=="suppressHydrationWarning"&&s!=="autoFocus"&&(ba.hasOwnProperty(s)?l!=null&&s==="onScroll"&&lt("scroll",t):l!=null&&Wh(t,s,l,o))}switch(n){case"input":dl(t),wm(t,i,!1);break;case"textarea":dl(t),Am(t);break;case"option":i.value!=null&&t.setAttribute("value",""+Mr(i.value));break;case"select":t.multiple=!!i.multiple,s=i.value,s!=null?uo(t,!!i.multiple,s,!1):i.defaultValue!=null&&uo(t,!!i.multiple,i.defaultValue,!0);break;default:typeof r.onClick=="function"&&(t.onclick=Dc)}switch(n){case"button":case"input":case"select":case"textarea":i=!!i.autoFocus;break e;case"img":i=!0;break e;default:i=!1}}i&&(e.flags|=4)}e.ref!==null&&(e.flags|=512,e.flags|=2097152)}return Ht(e),null;case 6:if(t&&e.stateNode!=null)Wx(t,e,t.memoizedProps,i);else{if(typeof i!="string"&&e.stateNode===null)throw Error(ce(166));if(n=es(za.current),es(fi.current),Sl(e)){if(i=e.stateNode,n=e.memoizedProps,i[oi]=e,(s=i.nodeValue!==n)&&(t=yn,t!==null))switch(t.tag){case 3:yl(i.nodeValue,n,(t.mode&1)!==0);break;case 5:t.memoizedProps.suppressHydrationWarning!==!0&&yl(i.nodeValue,n,(t.mode&1)!==0)}s&&(e.flags|=4)}else i=(n.nodeType===9?n:n.ownerDocument).createTextNode(i),i[oi]=e,e.stateNode=i}return Ht(e),null;case 13:if(ut(pt),i=e.memoizedState,t===null||t.memoizedState!==null&&t.memoizedState.dehydrated!==null){if(ft&&xn!==null&&e.mode&1&&!(e.flags&128))lx(),To(),e.flags|=98560,s=!1;else if(s=Sl(e),i!==null&&i.dehydrated!==null){if(t===null){if(!s)throw Error(ce(318));if(s=e.memoizedState,s=s!==null?s.dehydrated:null,!s)throw Error(ce(317));s[oi]=e}else To(),!(e.flags&128)&&(e.memoizedState=null),e.flags|=4;Ht(e),s=!1}else Wn!==null&&(hh(Wn),Wn=null),s=!0;if(!s)return e.flags&65536?e:null}return e.flags&128?(e.lanes=n,e):(i=i!==null,i!==(t!==null&&t.memoizedState!==null)&&i&&(e.child.flags|=8192,e.mode&1&&(t===null||pt.current&1?Tt===0&&(Tt=3):Ap())),e.updateQueue!==null&&(e.flags|=4),Ht(e),null);case 4:return bo(),sh(t,e),t===null&&Ua(e.stateNode.containerInfo),Ht(e),null;case 10:return cp(e.type._context),Ht(e),null;case 17:return un(e.type)&&Ic(),Ht(e),null;case 19:if(ut(pt),s=e.memoizedState,s===null)return Ht(e),null;if(i=(e.flags&128)!==0,o=s.rendering,o===null)if(i)Zo(s,!1);else{if(Tt!==0||t!==null&&t.flags&128)for(t=e.child;t!==null;){if(o=Hc(t),o!==null){for(e.flags|=128,Zo(s,!1),i=o.updateQueue,i!==null&&(e.updateQueue=i,e.flags|=4),e.subtreeFlags=0,i=n,n=e.child;n!==null;)s=n,t=i,s.flags&=14680066,o=s.alternate,o===null?(s.childLanes=0,s.lanes=t,s.child=null,s.subtreeFlags=0,s.memoizedProps=null,s.memoizedState=null,s.updateQueue=null,s.dependencies=null,s.stateNode=null):(s.childLanes=o.childLanes,s.lanes=o.lanes,s.child=o.child,s.subtreeFlags=0,s.deletions=null,s.memoizedProps=o.memoizedProps,s.memoizedState=o.memoizedState,s.updateQueue=o.updateQueue,s.type=o.type,t=o.dependencies,s.dependencies=t===null?null:{lanes:t.lanes,firstContext:t.firstContext}),n=n.sibling;return at(pt,pt.current&1|2),e.child}t=t.sibling}s.tail!==null&&yt()>Ro&&(e.flags|=128,i=!0,Zo(s,!1),e.lanes=4194304)}else{if(!i)if(t=Hc(o),t!==null){if(e.flags|=128,i=!0,n=t.updateQueue,n!==null&&(e.updateQueue=n,e.flags|=4),Zo(s,!0),s.tail===null&&s.tailMode==="hidden"&&!o.alternate&&!ft)return Ht(e),null}else 2*yt()-s.renderingStartTime>Ro&&n!==1073741824&&(e.flags|=128,i=!0,Zo(s,!1),e.lanes=4194304);s.isBackwards?(o.sibling=e.child,e.child=o):(n=s.last,n!==null?n.sibling=o:e.child=o,s.last=o)}return s.tail!==null?(e=s.tail,s.rendering=e,s.tail=e.sibling,s.renderingStartTime=yt(),e.sibling=null,n=pt.current,at(pt,i?n&1|2:n&1),e):(Ht(e),null);case 22:case 23:return Tp(),i=e.memoizedState!==null,t!==null&&t.memoizedState!==null!==i&&(e.flags|=8192),i&&e.mode&1?vn&1073741824&&(Ht(e),e.subtreeFlags&6&&(e.flags|=8192)):Ht(e),null;case 24:return null;case 25:return null}throw Error(ce(156,e.tag))}function zw(t,e){switch(sp(e),e.tag){case 1:return un(e.type)&&Ic(),t=e.flags,t&65536?(e.flags=t&-65537|128,e):null;case 3:return bo(),ut(cn),ut(jt),pp(),t=e.flags,t&65536&&!(t&128)?(e.flags=t&-65537|128,e):null;case 5:return hp(e),null;case 13:if(ut(pt),t=e.memoizedState,t!==null&&t.dehydrated!==null){if(e.alternate===null)throw Error(ce(340));To()}return t=e.flags,t&65536?(e.flags=t&-65537|128,e):null;case 19:return ut(pt),null;case 4:return bo(),null;case 10:return cp(e.type._context),null;case 22:case 23:return Tp(),null;case 24:return null;default:return null}}var wl=!1,Wt=!1,Bw=typeof WeakSet=="function"?WeakSet:Set,Se=null;function so(t,e){var n=t.ref;if(n!==null)if(typeof n=="function")try{n(null)}catch(i){_t(t,e,i)}else n.current=null}function oh(t,e,n){try{n()}catch(i){_t(t,e,i)}}var mg=!1;function Hw(t,e){if(Vd=Pc,t=q0(),ip(t)){if("selectionStart"in t)var n={start:t.selectionStart,end:t.selectionEnd};else e:{n=(n=t.ownerDocument)&&n.defaultView||window;var i=n.getSelection&&n.getSelection();if(i&&i.rangeCount!==0){n=i.anchorNode;var r=i.anchorOffset,s=i.focusNode;i=i.focusOffset;try{n.nodeType,s.nodeType}catch{n=null;break e}var o=0,a=-1,l=-1,c=0,f=0,h=t,u=null;t:for(;;){for(var p;h!==n||r!==0&&h.nodeType!==3||(a=o+r),h!==s||i!==0&&h.nodeType!==3||(l=o+i),h.nodeType===3&&(o+=h.nodeValue.length),(p=h.firstChild)!==null;)u=h,h=p;for(;;){if(h===t)break t;if(u===n&&++c===r&&(a=o),u===s&&++f===i&&(l=o),(p=h.nextSibling)!==null)break;h=u,u=h.parentNode}h=p}n=a===-1||l===-1?null:{start:a,end:l}}else n=null}n=n||{start:0,end:0}}else n=null;for(Wd={focusedElem:t,selectionRange:n},Pc=!1,Se=e;Se!==null;)if(e=Se,t=e.child,(e.subtreeFlags&1028)!==0&&t!==null)t.return=e,Se=t;else for(;Se!==null;){e=Se;try{var v=e.alternate;if(e.flags&1024)switch(e.tag){case 0:case 11:case 15:break;case 1:if(v!==null){var g=v.memoizedProps,m=v.memoizedState,d=e.stateNode,x=d.getSnapshotBeforeUpdate(e.elementType===e.type?g:Gn(e.type,g),m);d.__reactInternalSnapshotBeforeUpdate=x}break;case 3:var _=e.stateNode.containerInfo;_.nodeType===1?_.textContent="":_.nodeType===9&&_.documentElement&&_.removeChild(_.documentElement);break;case 5:case 6:case 4:case 17:break;default:throw Error(ce(163))}}catch(S){_t(e,e.return,S)}if(t=e.sibling,t!==null){t.return=e.return,Se=t;break}Se=e.return}return v=mg,mg=!1,v}function Ea(t,e,n){var i=e.updateQueue;if(i=i!==null?i.lastEffect:null,i!==null){var r=i=i.next;do{if((r.tag&t)===t){var s=r.destroy;r.destroy=void 0,s!==void 0&&oh(e,n,s)}r=r.next}while(r!==i)}}function Su(t,e){if(e=e.updateQueue,e=e!==null?e.lastEffect:null,e!==null){var n=e=e.next;do{if((n.tag&t)===t){var i=n.create;n.destroy=i()}n=n.next}while(n!==e)}}function ah(t){var e=t.ref;if(e!==null){var n=t.stateNode;switch(t.tag){case 5:t=n;break;default:t=n}typeof e=="function"?e(t):e.current=t}}function jx(t){var e=t.alternate;e!==null&&(t.alternate=null,jx(e)),t.child=null,t.deletions=null,t.sibling=null,t.tag===5&&(e=t.stateNode,e!==null&&(delete e[oi],delete e[Fa],delete e[$d],delete e[Mw],delete e[ww])),t.stateNode=null,t.return=null,t.dependencies=null,t.memoizedProps=null,t.memoizedState=null,t.pendingProps=null,t.stateNode=null,t.updateQueue=null}function Xx(t){return t.tag===5||t.tag===3||t.tag===4}function gg(t){e:for(;;){for(;t.sibling===null;){if(t.return===null||Xx(t.return))return null;t=t.return}for(t.sibling.return=t.return,t=t.sibling;t.tag!==5&&t.tag!==6&&t.tag!==18;){if(t.flags&2||t.child===null||t.tag===4)continue e;t.child.return=t,t=t.child}if(!(t.flags&2))return t.stateNode}}function lh(t,e,n){var i=t.tag;if(i===5||i===6)t=t.stateNode,e?n.nodeType===8?n.parentNode.insertBefore(t,e):n.insertBefore(t,e):(n.nodeType===8?(e=n.parentNode,e.insertBefore(t,n)):(e=n,e.appendChild(t)),n=n._reactRootContainer,n!=null||e.onclick!==null||(e.onclick=Dc));else if(i!==4&&(t=t.child,t!==null))for(lh(t,e,n),t=t.sibling;t!==null;)lh(t,e,n),t=t.sibling}function ch(t,e,n){var i=t.tag;if(i===5||i===6)t=t.stateNode,e?n.insertBefore(t,e):n.appendChild(t);else if(i!==4&&(t=t.child,t!==null))for(ch(t,e,n),t=t.sibling;t!==null;)ch(t,e,n),t=t.sibling}var Ot=null,Vn=!1;function Wi(t,e,n){for(n=n.child;n!==null;)$x(t,e,n),n=n.sibling}function $x(t,e,n){if(ui&&typeof ui.onCommitFiberUnmount=="function")try{ui.onCommitFiberUnmount(hu,n)}catch{}switch(n.tag){case 5:Wt||so(n,e);case 6:var i=Ot,r=Vn;Ot=null,Wi(t,e,n),Ot=i,Vn=r,Ot!==null&&(Vn?(t=Ot,n=n.stateNode,t.nodeType===8?t.parentNode.removeChild(n):t.removeChild(n)):Ot.removeChild(n.stateNode));break;case 18:Ot!==null&&(Vn?(t=Ot,n=n.stateNode,t.nodeType===8?df(t.parentNode,n):t.nodeType===1&&df(t,n),Na(t)):df(Ot,n.stateNode));break;case 4:i=Ot,r=Vn,Ot=n.stateNode.containerInfo,Vn=!0,Wi(t,e,n),Ot=i,Vn=r;break;case 0:case 11:case 14:case 15:if(!Wt&&(i=n.updateQueue,i!==null&&(i=i.lastEffect,i!==null))){r=i=i.next;do{var s=r,o=s.destroy;s=s.tag,o!==void 0&&(s&2||s&4)&&oh(n,e,o),r=r.next}while(r!==i)}Wi(t,e,n);break;case 1:if(!Wt&&(so(n,e),i=n.stateNode,typeof i.componentWillUnmount=="function"))try{i.props=n.memoizedProps,i.state=n.memoizedState,i.componentWillUnmount()}catch(a){_t(n,e,a)}Wi(t,e,n);break;case 21:Wi(t,e,n);break;case 22:n.mode&1?(Wt=(i=Wt)||n.memoizedState!==null,Wi(t,e,n),Wt=i):Wi(t,e,n);break;default:Wi(t,e,n)}}function vg(t){var e=t.updateQueue;if(e!==null){t.updateQueue=null;var n=t.stateNode;n===null&&(n=t.stateNode=new Bw),e.forEach(function(i){var r=Kw.bind(null,t,i);n.has(i)||(n.add(i),i.then(r,r))})}}function kn(t,e){var n=e.deletions;if(n!==null)for(var i=0;i<n.length;i++){var r=n[i];try{var s=t,o=e,a=o;e:for(;a!==null;){switch(a.tag){case 5:Ot=a.stateNode,Vn=!1;break e;case 3:Ot=a.stateNode.containerInfo,Vn=!0;break e;case 4:Ot=a.stateNode.containerInfo,Vn=!0;break e}a=a.return}if(Ot===null)throw Error(ce(160));$x(s,o,r),Ot=null,Vn=!1;var l=r.alternate;l!==null&&(l.return=null),r.return=null}catch(c){_t(r,e,c)}}if(e.subtreeFlags&12854)for(e=e.child;e!==null;)Yx(e,t),e=e.sibling}function Yx(t,e){var n=t.alternate,i=t.flags;switch(t.tag){case 0:case 11:case 14:case 15:if(kn(e,t),ni(t),i&4){try{Ea(3,t,t.return),Su(3,t)}catch(g){_t(t,t.return,g)}try{Ea(5,t,t.return)}catch(g){_t(t,t.return,g)}}break;case 1:kn(e,t),ni(t),i&512&&n!==null&&so(n,n.return);break;case 5:if(kn(e,t),ni(t),i&512&&n!==null&&so(n,n.return),t.flags&32){var r=t.stateNode;try{Ca(r,"")}catch(g){_t(t,t.return,g)}}if(i&4&&(r=t.stateNode,r!=null)){var s=t.memoizedProps,o=n!==null?n.memoizedProps:s,a=t.type,l=t.updateQueue;if(t.updateQueue=null,l!==null)try{a==="input"&&s.type==="radio"&&s.name!=null&&g0(r,s),Dd(a,o);var c=Dd(a,s);for(o=0;o<l.length;o+=2){var f=l[o],h=l[o+1];f==="style"?S0(r,h):f==="dangerouslySetInnerHTML"?x0(r,h):f==="children"?Ca(r,h):Wh(r,f,h,c)}switch(a){case"input":Cd(r,s);break;case"textarea":v0(r,s);break;case"select":var u=r._wrapperState.wasMultiple;r._wrapperState.wasMultiple=!!s.multiple;var p=s.value;p!=null?uo(r,!!s.multiple,p,!1):u!==!!s.multiple&&(s.defaultValue!=null?uo(r,!!s.multiple,s.defaultValue,!0):uo(r,!!s.multiple,s.multiple?[]:"",!1))}r[Fa]=s}catch(g){_t(t,t.return,g)}}break;case 6:if(kn(e,t),ni(t),i&4){if(t.stateNode===null)throw Error(ce(162));r=t.stateNode,s=t.memoizedProps;try{r.nodeValue=s}catch(g){_t(t,t.return,g)}}break;case 3:if(kn(e,t),ni(t),i&4&&n!==null&&n.memoizedState.isDehydrated)try{Na(e.containerInfo)}catch(g){_t(t,t.return,g)}break;case 4:kn(e,t),ni(t);break;case 13:kn(e,t),ni(t),r=t.child,r.flags&8192&&(s=r.memoizedState!==null,r.stateNode.isHidden=s,!s||r.alternate!==null&&r.alternate.memoizedState!==null||(Mp=yt())),i&4&&vg(t);break;case 22:if(f=n!==null&&n.memoizedState!==null,t.mode&1?(Wt=(c=Wt)||f,kn(e,t),Wt=c):kn(e,t),ni(t),i&8192){if(c=t.memoizedState!==null,(t.stateNode.isHidden=c)&&!f&&t.mode&1)for(Se=t,f=t.child;f!==null;){for(h=Se=f;Se!==null;){switch(u=Se,p=u.child,u.tag){case 0:case 11:case 14:case 15:Ea(4,u,u.return);break;case 1:so(u,u.return);var v=u.stateNode;if(typeof v.componentWillUnmount=="function"){i=u,n=u.return;try{e=i,v.props=e.memoizedProps,v.state=e.memoizedState,v.componentWillUnmount()}catch(g){_t(i,n,g)}}break;case 5:so(u,u.return);break;case 22:if(u.memoizedState!==null){xg(h);continue}}p!==null?(p.return=u,Se=p):xg(h)}f=f.sibling}e:for(f=null,h=t;;){if(h.tag===5){if(f===null){f=h;try{r=h.stateNode,c?(s=r.style,typeof s.setProperty=="function"?s.setProperty("display","none","important"):s.display="none"):(a=h.stateNode,l=h.memoizedProps.style,o=l!=null&&l.hasOwnProperty("display")?l.display:null,a.style.display=y0("display",o))}catch(g){_t(t,t.return,g)}}}else if(h.tag===6){if(f===null)try{h.stateNode.nodeValue=c?"":h.memoizedProps}catch(g){_t(t,t.return,g)}}else if((h.tag!==22&&h.tag!==23||h.memoizedState===null||h===t)&&h.child!==null){h.child.return=h,h=h.child;continue}if(h===t)break e;for(;h.sibling===null;){if(h.return===null||h.return===t)break e;f===h&&(f=null),h=h.return}f===h&&(f=null),h.sibling.return=h.return,h=h.sibling}}break;case 19:kn(e,t),ni(t),i&4&&vg(t);break;case 21:break;default:kn(e,t),ni(t)}}function ni(t){var e=t.flags;if(e&2){try{e:{for(var n=t.return;n!==null;){if(Xx(n)){var i=n;break e}n=n.return}throw Error(ce(160))}switch(i.tag){case 5:var r=i.stateNode;i.flags&32&&(Ca(r,""),i.flags&=-33);var s=gg(t);ch(t,s,r);break;case 3:case 4:var o=i.stateNode.containerInfo,a=gg(t);lh(t,a,o);break;default:throw Error(ce(161))}}catch(l){_t(t,t.return,l)}t.flags&=-3}e&4096&&(t.flags&=-4097)}function Gw(t,e,n){Se=t,qx(t)}function qx(t,e,n){for(var i=(t.mode&1)!==0;Se!==null;){var r=Se,s=r.child;if(r.tag===22&&i){var o=r.memoizedState!==null||wl;if(!o){var a=r.alternate,l=a!==null&&a.memoizedState!==null||Wt;a=wl;var c=Wt;if(wl=o,(Wt=l)&&!c)for(Se=r;Se!==null;)o=Se,l=o.child,o.tag===22&&o.memoizedState!==null?yg(r):l!==null?(l.return=o,Se=l):yg(r);for(;s!==null;)Se=s,qx(s),s=s.sibling;Se=r,wl=a,Wt=c}_g(t)}else r.subtreeFlags&8772&&s!==null?(s.return=r,Se=s):_g(t)}}function _g(t){for(;Se!==null;){var e=Se;if(e.flags&8772){var n=e.alternate;try{if(e.flags&8772)switch(e.tag){case 0:case 11:case 15:Wt||Su(5,e);break;case 1:var i=e.stateNode;if(e.flags&4&&!Wt)if(n===null)i.componentDidMount();else{var r=e.elementType===e.type?n.memoizedProps:Gn(e.type,n.memoizedProps);i.componentDidUpdate(r,n.memoizedState,i.__reactInternalSnapshotBeforeUpdate)}var s=e.updateQueue;s!==null&&ng(e,s,i);break;case 3:var o=e.updateQueue;if(o!==null){if(n=null,e.child!==null)switch(e.child.tag){case 5:n=e.child.stateNode;break;case 1:n=e.child.stateNode}ng(e,o,n)}break;case 5:var a=e.stateNode;if(n===null&&e.flags&4){n=a;var l=e.memoizedProps;switch(e.type){case"button":case"input":case"select":case"textarea":l.autoFocus&&n.focus();break;case"img":l.src&&(n.src=l.src)}}break;case 6:break;case 4:break;case 12:break;case 13:if(e.memoizedState===null){var c=e.alternate;if(c!==null){var f=c.memoizedState;if(f!==null){var h=f.dehydrated;h!==null&&Na(h)}}}break;case 19:case 17:case 21:case 22:case 23:case 25:break;default:throw Error(ce(163))}Wt||e.flags&512&&ah(e)}catch(u){_t(e,e.return,u)}}if(e===t){Se=null;break}if(n=e.sibling,n!==null){n.return=e.return,Se=n;break}Se=e.return}}function xg(t){for(;Se!==null;){var e=Se;if(e===t){Se=null;break}var n=e.sibling;if(n!==null){n.return=e.return,Se=n;break}Se=e.return}}function yg(t){for(;Se!==null;){var e=Se;try{switch(e.tag){case 0:case 11:case 15:var n=e.return;try{Su(4,e)}catch(l){_t(e,n,l)}break;case 1:var i=e.stateNode;if(typeof i.componentDidMount=="function"){var r=e.return;try{i.componentDidMount()}catch(l){_t(e,r,l)}}var s=e.return;try{ah(e)}catch(l){_t(e,s,l)}break;case 5:var o=e.return;try{ah(e)}catch(l){_t(e,o,l)}}}catch(l){_t(e,e.return,l)}if(e===t){Se=null;break}var a=e.sibling;if(a!==null){a.return=e.return,Se=a;break}Se=e.return}}var Vw=Math.ceil,Wc=Hi.ReactCurrentDispatcher,Sp=Hi.ReactCurrentOwner,Un=Hi.ReactCurrentBatchConfig,Je=0,It=null,Et=null,Ft=0,vn=0,oo=Lr(0),Tt=0,Va=null,ds=0,Eu=0,Ep=0,Ma=null,on=null,Mp=0,Ro=1/0,Mi=null,jc=!1,uh=null,mr=null,Tl=!1,ar=null,Xc=0,wa=0,fh=null,gc=-1,vc=0;function Qt(){return Je&6?yt():gc!==-1?gc:gc=yt()}function gr(t){return t.mode&1?Je&2&&Ft!==0?Ft&-Ft:Aw.transition!==null?(vc===0&&(vc=D0()),vc):(t=rt,t!==0||(t=window.event,t=t===void 0?16:B0(t.type)),t):1}function qn(t,e,n,i){if(50<wa)throw wa=0,fh=null,Error(ce(185));Qa(t,n,i),(!(Je&2)||t!==It)&&(t===It&&(!(Je&2)&&(Eu|=n),Tt===4&&ir(t,Ft)),fn(t,i),n===1&&Je===0&&!(e.mode&1)&&(Ro=yt()+500,_u&&Nr()))}function fn(t,e){var n=t.callbackNode;AM(t,e);var i=Rc(t,t===It?Ft:0);if(i===0)n!==null&&Rm(n),t.callbackNode=null,t.callbackPriority=0;else if(e=i&-i,t.callbackPriority!==e){if(n!=null&&Rm(n),e===1)t.tag===0?Tw(Sg.bind(null,t)):sx(Sg.bind(null,t)),Sw(function(){!(Je&6)&&Nr()}),n=null;else{switch(I0(i)){case 1:n=qh;break;case 4:n=L0;break;case 16:n=Cc;break;case 536870912:n=N0;break;default:n=Cc}n=iy(n,Kx.bind(null,t))}t.callbackPriority=e,t.callbackNode=n}}function Kx(t,e){if(gc=-1,vc=0,Je&6)throw Error(ce(327));var n=t.callbackNode;if(go()&&t.callbackNode!==n)return null;var i=Rc(t,t===It?Ft:0);if(i===0)return null;if(i&30||i&t.expiredLanes||e)e=$c(t,i);else{e=i;var r=Je;Je|=2;var s=Qx();(It!==t||Ft!==e)&&(Mi=null,Ro=yt()+500,ts(t,e));do try{Xw();break}catch(a){Zx(t,a)}while(!0);lp(),Wc.current=s,Je=r,Et!==null?e=0:(It=null,Ft=0,e=Tt)}if(e!==0){if(e===2&&(r=kd(t),r!==0&&(i=r,e=dh(t,r))),e===1)throw n=Va,ts(t,0),ir(t,i),fn(t,yt()),n;if(e===6)ir(t,i);else{if(r=t.current.alternate,!(i&30)&&!Ww(r)&&(e=$c(t,i),e===2&&(s=kd(t),s!==0&&(i=s,e=dh(t,s))),e===1))throw n=Va,ts(t,0),ir(t,i),fn(t,yt()),n;switch(t.finishedWork=r,t.finishedLanes=i,e){case 0:case 1:throw Error(ce(345));case 2:$r(t,on,Mi);break;case 3:if(ir(t,i),(i&130023424)===i&&(e=Mp+500-yt(),10<e)){if(Rc(t,0)!==0)break;if(r=t.suspendedLanes,(r&i)!==i){Qt(),t.pingedLanes|=t.suspendedLanes&r;break}t.timeoutHandle=Xd($r.bind(null,t,on,Mi),e);break}$r(t,on,Mi);break;case 4:if(ir(t,i),(i&4194240)===i)break;for(e=t.eventTimes,r=-1;0<i;){var o=31-Yn(i);s=1<<o,o=e[o],o>r&&(r=o),i&=~s}if(i=r,i=yt()-i,i=(120>i?120:480>i?480:1080>i?1080:1920>i?1920:3e3>i?3e3:4320>i?4320:1960*Vw(i/1960))-i,10<i){t.timeoutHandle=Xd($r.bind(null,t,on,Mi),i);break}$r(t,on,Mi);break;case 5:$r(t,on,Mi);break;default:throw Error(ce(329))}}}return fn(t,yt()),t.callbackNode===n?Kx.bind(null,t):null}function dh(t,e){var n=Ma;return t.current.memoizedState.isDehydrated&&(ts(t,e).flags|=256),t=$c(t,e),t!==2&&(e=on,on=n,e!==null&&hh(e)),t}function hh(t){on===null?on=t:on.push.apply(on,t)}function Ww(t){for(var e=t;;){if(e.flags&16384){var n=e.updateQueue;if(n!==null&&(n=n.stores,n!==null))for(var i=0;i<n.length;i++){var r=n[i],s=r.getSnapshot;r=r.value;try{if(!Qn(s(),r))return!1}catch{return!1}}}if(n=e.child,e.subtreeFlags&16384&&n!==null)n.return=e,e=n;else{if(e===t)break;for(;e.sibling===null;){if(e.return===null||e.return===t)return!0;e=e.return}e.sibling.return=e.return,e=e.sibling}}return!0}function ir(t,e){for(e&=~Ep,e&=~Eu,t.suspendedLanes|=e,t.pingedLanes&=~e,t=t.expirationTimes;0<e;){var n=31-Yn(e),i=1<<n;t[n]=-1,e&=~i}}function Sg(t){if(Je&6)throw Error(ce(327));go();var e=Rc(t,0);if(!(e&1))return fn(t,yt()),null;var n=$c(t,e);if(t.tag!==0&&n===2){var i=kd(t);i!==0&&(e=i,n=dh(t,i))}if(n===1)throw n=Va,ts(t,0),ir(t,e),fn(t,yt()),n;if(n===6)throw Error(ce(345));return t.finishedWork=t.current.alternate,t.finishedLanes=e,$r(t,on,Mi),fn(t,yt()),null}function wp(t,e){var n=Je;Je|=1;try{return t(e)}finally{Je=n,Je===0&&(Ro=yt()+500,_u&&Nr())}}function hs(t){ar!==null&&ar.tag===0&&!(Je&6)&&go();var e=Je;Je|=1;var n=Un.transition,i=rt;try{if(Un.transition=null,rt=1,t)return t()}finally{rt=i,Un.transition=n,Je=e,!(Je&6)&&Nr()}}function Tp(){vn=oo.current,ut(oo)}function ts(t,e){t.finishedWork=null,t.finishedLanes=0;var n=t.timeoutHandle;if(n!==-1&&(t.timeoutHandle=-1,yw(n)),Et!==null)for(n=Et.return;n!==null;){var i=n;switch(sp(i),i.tag){case 1:i=i.type.childContextTypes,i!=null&&Ic();break;case 3:bo(),ut(cn),ut(jt),pp();break;case 5:hp(i);break;case 4:bo();break;case 13:ut(pt);break;case 19:ut(pt);break;case 10:cp(i.type._context);break;case 22:case 23:Tp()}n=n.return}if(It=t,Et=t=vr(t.current,null),Ft=vn=e,Tt=0,Va=null,Ep=Eu=ds=0,on=Ma=null,Jr!==null){for(e=0;e<Jr.length;e++)if(n=Jr[e],i=n.interleaved,i!==null){n.interleaved=null;var r=i.next,s=n.pending;if(s!==null){var o=s.next;s.next=r,i.next=o}n.pending=i}Jr=null}return t}function Zx(t,e){do{var n=Et;try{if(lp(),hc.current=Vc,Gc){for(var i=mt.memoizedState;i!==null;){var r=i.queue;r!==null&&(r.pending=null),i=i.next}Gc=!1}if(fs=0,Lt=wt=mt=null,Sa=!1,Ba=0,Sp.current=null,n===null||n.return===null){Tt=1,Va=e,Et=null;break}e:{var s=t,o=n.return,a=n,l=e;if(e=Ft,a.flags|=32768,l!==null&&typeof l=="object"&&typeof l.then=="function"){var c=l,f=a,h=f.tag;if(!(f.mode&1)&&(h===0||h===11||h===15)){var u=f.alternate;u?(f.updateQueue=u.updateQueue,f.memoizedState=u.memoizedState,f.lanes=u.lanes):(f.updateQueue=null,f.memoizedState=null)}var p=lg(o);if(p!==null){p.flags&=-257,cg(p,o,a,s,e),p.mode&1&&ag(s,c,e),e=p,l=c;var v=e.updateQueue;if(v===null){var g=new Set;g.add(l),e.updateQueue=g}else v.add(l);break e}else{if(!(e&1)){ag(s,c,e),Ap();break e}l=Error(ce(426))}}else if(ft&&a.mode&1){var m=lg(o);if(m!==null){!(m.flags&65536)&&(m.flags|=256),cg(m,o,a,s,e),op(Co(l,a));break e}}s=l=Co(l,a),Tt!==4&&(Tt=2),Ma===null?Ma=[s]:Ma.push(s),s=o;do{switch(s.tag){case 3:s.flags|=65536,e&=-e,s.lanes|=e;var d=Ix(s,l,e);tg(s,d);break e;case 1:a=l;var x=s.type,_=s.stateNode;if(!(s.flags&128)&&(typeof x.getDerivedStateFromError=="function"||_!==null&&typeof _.componentDidCatch=="function"&&(mr===null||!mr.has(_)))){s.flags|=65536,e&=-e,s.lanes|=e;var S=Ux(s,a,e);tg(s,S);break e}}s=s.return}while(s!==null)}ey(n)}catch(A){e=A,Et===n&&n!==null&&(Et=n=n.return);continue}break}while(!0)}function Qx(){var t=Wc.current;return Wc.current=Vc,t===null?Vc:t}function Ap(){(Tt===0||Tt===3||Tt===2)&&(Tt=4),It===null||!(ds&268435455)&&!(Eu&268435455)||ir(It,Ft)}function $c(t,e){var n=Je;Je|=2;var i=Qx();(It!==t||Ft!==e)&&(Mi=null,ts(t,e));do try{jw();break}catch(r){Zx(t,r)}while(!0);if(lp(),Je=n,Wc.current=i,Et!==null)throw Error(ce(261));return It=null,Ft=0,Tt}function jw(){for(;Et!==null;)Jx(Et)}function Xw(){for(;Et!==null&&!vM();)Jx(Et)}function Jx(t){var e=ny(t.alternate,t,vn);t.memoizedProps=t.pendingProps,e===null?ey(t):Et=e,Sp.current=null}function ey(t){var e=t;do{var n=e.alternate;if(t=e.return,e.flags&32768){if(n=zw(n,e),n!==null){n.flags&=32767,Et=n;return}if(t!==null)t.flags|=32768,t.subtreeFlags=0,t.deletions=null;else{Tt=6,Et=null;return}}else if(n=kw(n,e,vn),n!==null){Et=n;return}if(e=e.sibling,e!==null){Et=e;return}Et=e=t}while(e!==null);Tt===0&&(Tt=5)}function $r(t,e,n){var i=rt,r=Un.transition;try{Un.transition=null,rt=1,$w(t,e,n,i)}finally{Un.transition=r,rt=i}return null}function $w(t,e,n,i){do go();while(ar!==null);if(Je&6)throw Error(ce(327));n=t.finishedWork;var r=t.finishedLanes;if(n===null)return null;if(t.finishedWork=null,t.finishedLanes=0,n===t.current)throw Error(ce(177));t.callbackNode=null,t.callbackPriority=0;var s=n.lanes|n.childLanes;if(bM(t,s),t===It&&(Et=It=null,Ft=0),!(n.subtreeFlags&2064)&&!(n.flags&2064)||Tl||(Tl=!0,iy(Cc,function(){return go(),null})),s=(n.flags&15990)!==0,n.subtreeFlags&15990||s){s=Un.transition,Un.transition=null;var o=rt;rt=1;var a=Je;Je|=4,Sp.current=null,Hw(t,n),Yx(n,t),hw(Wd),Pc=!!Vd,Wd=Vd=null,t.current=n,Gw(n),_M(),Je=a,rt=o,Un.transition=s}else t.current=n;if(Tl&&(Tl=!1,ar=t,Xc=r),s=t.pendingLanes,s===0&&(mr=null),SM(n.stateNode),fn(t,yt()),e!==null)for(i=t.onRecoverableError,n=0;n<e.length;n++)r=e[n],i(r.value,{componentStack:r.stack,digest:r.digest});if(jc)throw jc=!1,t=uh,uh=null,t;return Xc&1&&t.tag!==0&&go(),s=t.pendingLanes,s&1?t===fh?wa++:(wa=0,fh=t):wa=0,Nr(),null}function go(){if(ar!==null){var t=I0(Xc),e=Un.transition,n=rt;try{if(Un.transition=null,rt=16>t?16:t,ar===null)var i=!1;else{if(t=ar,ar=null,Xc=0,Je&6)throw Error(ce(331));var r=Je;for(Je|=4,Se=t.current;Se!==null;){var s=Se,o=s.child;if(Se.flags&16){var a=s.deletions;if(a!==null){for(var l=0;l<a.length;l++){var c=a[l];for(Se=c;Se!==null;){var f=Se;switch(f.tag){case 0:case 11:case 15:Ea(8,f,s)}var h=f.child;if(h!==null)h.return=f,Se=h;else for(;Se!==null;){f=Se;var u=f.sibling,p=f.return;if(jx(f),f===c){Se=null;break}if(u!==null){u.return=p,Se=u;break}Se=p}}}var v=s.alternate;if(v!==null){var g=v.child;if(g!==null){v.child=null;do{var m=g.sibling;g.sibling=null,g=m}while(g!==null)}}Se=s}}if(s.subtreeFlags&2064&&o!==null)o.return=s,Se=o;else e:for(;Se!==null;){if(s=Se,s.flags&2048)switch(s.tag){case 0:case 11:case 15:Ea(9,s,s.return)}var d=s.sibling;if(d!==null){d.return=s.return,Se=d;break e}Se=s.return}}var x=t.current;for(Se=x;Se!==null;){o=Se;var _=o.child;if(o.subtreeFlags&2064&&_!==null)_.return=o,Se=_;else e:for(o=x;Se!==null;){if(a=Se,a.flags&2048)try{switch(a.tag){case 0:case 11:case 15:Su(9,a)}}catch(A){_t(a,a.return,A)}if(a===o){Se=null;break e}var S=a.sibling;if(S!==null){S.return=a.return,Se=S;break e}Se=a.return}}if(Je=r,Nr(),ui&&typeof ui.onPostCommitFiberRoot=="function")try{ui.onPostCommitFiberRoot(hu,t)}catch{}i=!0}return i}finally{rt=n,Un.transition=e}}return!1}function Eg(t,e,n){e=Co(n,e),e=Ix(t,e,1),t=pr(t,e,1),e=Qt(),t!==null&&(Qa(t,1,e),fn(t,e))}function _t(t,e,n){if(t.tag===3)Eg(t,t,n);else for(;e!==null;){if(e.tag===3){Eg(e,t,n);break}else if(e.tag===1){var i=e.stateNode;if(typeof e.type.getDerivedStateFromError=="function"||typeof i.componentDidCatch=="function"&&(mr===null||!mr.has(i))){t=Co(n,t),t=Ux(e,t,1),e=pr(e,t,1),t=Qt(),e!==null&&(Qa(e,1,t),fn(e,t));break}}e=e.return}}function Yw(t,e,n){var i=t.pingCache;i!==null&&i.delete(e),e=Qt(),t.pingedLanes|=t.suspendedLanes&n,It===t&&(Ft&n)===n&&(Tt===4||Tt===3&&(Ft&130023424)===Ft&&500>yt()-Mp?ts(t,0):Ep|=n),fn(t,e)}function ty(t,e){e===0&&(t.mode&1?(e=ml,ml<<=1,!(ml&130023424)&&(ml=4194304)):e=1);var n=Qt();t=Fi(t,e),t!==null&&(Qa(t,e,n),fn(t,n))}function qw(t){var e=t.memoizedState,n=0;e!==null&&(n=e.retryLane),ty(t,n)}function Kw(t,e){var n=0;switch(t.tag){case 13:var i=t.stateNode,r=t.memoizedState;r!==null&&(n=r.retryLane);break;case 19:i=t.stateNode;break;default:throw Error(ce(314))}i!==null&&i.delete(e),ty(t,n)}var ny;ny=function(t,e,n){if(t!==null)if(t.memoizedProps!==e.pendingProps||cn.current)ln=!0;else{if(!(t.lanes&n)&&!(e.flags&128))return ln=!1,Fw(t,e,n);ln=!!(t.flags&131072)}else ln=!1,ft&&e.flags&1048576&&ox(e,Fc,e.index);switch(e.lanes=0,e.tag){case 2:var i=e.type;mc(t,e),t=e.pendingProps;var r=wo(e,jt.current);mo(e,n),r=gp(null,e,i,t,r,n);var s=vp();return e.flags|=1,typeof r=="object"&&r!==null&&typeof r.render=="function"&&r.$$typeof===void 0?(e.tag=1,e.memoizedState=null,e.updateQueue=null,un(i)?(s=!0,Uc(e)):s=!1,e.memoizedState=r.state!==null&&r.state!==void 0?r.state:null,fp(e),r.updater=yu,e.stateNode=r,r._reactInternals=e,Jd(e,i,t,n),e=nh(null,e,i,!0,s,n)):(e.tag=0,ft&&s&&rp(e),qt(null,e,r,n),e=e.child),e;case 16:i=e.elementType;e:{switch(mc(t,e),t=e.pendingProps,r=i._init,i=r(i._payload),e.type=i,r=e.tag=Qw(i),t=Gn(i,t),r){case 0:e=th(null,e,i,t,n);break e;case 1:e=dg(null,e,i,t,n);break e;case 11:e=ug(null,e,i,t,n);break e;case 14:e=fg(null,e,i,Gn(i.type,t),n);break e}throw Error(ce(306,i,""))}return e;case 0:return i=e.type,r=e.pendingProps,r=e.elementType===i?r:Gn(i,r),th(t,e,i,r,n);case 1:return i=e.type,r=e.pendingProps,r=e.elementType===i?r:Gn(i,r),dg(t,e,i,r,n);case 3:e:{if(zx(e),t===null)throw Error(ce(387));i=e.pendingProps,s=e.memoizedState,r=s.element,dx(t,e),Bc(e,i,null,n);var o=e.memoizedState;if(i=o.element,s.isDehydrated)if(s={element:i,isDehydrated:!1,cache:o.cache,pendingSuspenseBoundaries:o.pendingSuspenseBoundaries,transitions:o.transitions},e.updateQueue.baseState=s,e.memoizedState=s,e.flags&256){r=Co(Error(ce(423)),e),e=hg(t,e,i,n,r);break e}else if(i!==r){r=Co(Error(ce(424)),e),e=hg(t,e,i,n,r);break e}else for(xn=hr(e.stateNode.containerInfo.firstChild),yn=e,ft=!0,Wn=null,n=ux(e,null,i,n),e.child=n;n;)n.flags=n.flags&-3|4096,n=n.sibling;else{if(To(),i===r){e=ki(t,e,n);break e}qt(t,e,i,n)}e=e.child}return e;case 5:return hx(e),t===null&&Kd(e),i=e.type,r=e.pendingProps,s=t!==null?t.memoizedProps:null,o=r.children,jd(i,r)?o=null:s!==null&&jd(i,s)&&(e.flags|=32),kx(t,e),qt(t,e,o,n),e.child;case 6:return t===null&&Kd(e),null;case 13:return Bx(t,e,n);case 4:return dp(e,e.stateNode.containerInfo),i=e.pendingProps,t===null?e.child=Ao(e,null,i,n):qt(t,e,i,n),e.child;case 11:return i=e.type,r=e.pendingProps,r=e.elementType===i?r:Gn(i,r),ug(t,e,i,r,n);case 7:return qt(t,e,e.pendingProps,n),e.child;case 8:return qt(t,e,e.pendingProps.children,n),e.child;case 12:return qt(t,e,e.pendingProps.children,n),e.child;case 10:e:{if(i=e.type._context,r=e.pendingProps,s=e.memoizedProps,o=r.value,at(kc,i._currentValue),i._currentValue=o,s!==null)if(Qn(s.value,o)){if(s.children===r.children&&!cn.current){e=ki(t,e,n);break e}}else for(s=e.child,s!==null&&(s.return=e);s!==null;){var a=s.dependencies;if(a!==null){o=s.child;for(var l=a.firstContext;l!==null;){if(l.context===i){if(s.tag===1){l=Li(-1,n&-n),l.tag=2;var c=s.updateQueue;if(c!==null){c=c.shared;var f=c.pending;f===null?l.next=l:(l.next=f.next,f.next=l),c.pending=l}}s.lanes|=n,l=s.alternate,l!==null&&(l.lanes|=n),Zd(s.return,n,e),a.lanes|=n;break}l=l.next}}else if(s.tag===10)o=s.type===e.type?null:s.child;else if(s.tag===18){if(o=s.return,o===null)throw Error(ce(341));o.lanes|=n,a=o.alternate,a!==null&&(a.lanes|=n),Zd(o,n,e),o=s.sibling}else o=s.child;if(o!==null)o.return=s;else for(o=s;o!==null;){if(o===e){o=null;break}if(s=o.sibling,s!==null){s.return=o.return,o=s;break}o=o.return}s=o}qt(t,e,r.children,n),e=e.child}return e;case 9:return r=e.type,i=e.pendingProps.children,mo(e,n),r=On(r),i=i(r),e.flags|=1,qt(t,e,i,n),e.child;case 14:return i=e.type,r=Gn(i,e.pendingProps),r=Gn(i.type,r),fg(t,e,i,r,n);case 15:return Ox(t,e,e.type,e.pendingProps,n);case 17:return i=e.type,r=e.pendingProps,r=e.elementType===i?r:Gn(i,r),mc(t,e),e.tag=1,un(i)?(t=!0,Uc(e)):t=!1,mo(e,n),Dx(e,i,r),Jd(e,i,r,n),nh(null,e,i,!0,t,n);case 19:return Hx(t,e,n);case 22:return Fx(t,e,n)}throw Error(ce(156,e.tag))};function iy(t,e){return P0(t,e)}function Zw(t,e,n,i){this.tag=t,this.key=n,this.sibling=this.child=this.return=this.stateNode=this.type=this.elementType=null,this.index=0,this.ref=null,this.pendingProps=e,this.dependencies=this.memoizedState=this.updateQueue=this.memoizedProps=null,this.mode=i,this.subtreeFlags=this.flags=0,this.deletions=null,this.childLanes=this.lanes=0,this.alternate=null}function In(t,e,n,i){return new Zw(t,e,n,i)}function bp(t){return t=t.prototype,!(!t||!t.isReactComponent)}function Qw(t){if(typeof t=="function")return bp(t)?1:0;if(t!=null){if(t=t.$$typeof,t===Xh)return 11;if(t===$h)return 14}return 2}function vr(t,e){var n=t.alternate;return n===null?(n=In(t.tag,e,t.key,t.mode),n.elementType=t.elementType,n.type=t.type,n.stateNode=t.stateNode,n.alternate=t,t.alternate=n):(n.pendingProps=e,n.type=t.type,n.flags=0,n.subtreeFlags=0,n.deletions=null),n.flags=t.flags&14680064,n.childLanes=t.childLanes,n.lanes=t.lanes,n.child=t.child,n.memoizedProps=t.memoizedProps,n.memoizedState=t.memoizedState,n.updateQueue=t.updateQueue,e=t.dependencies,n.dependencies=e===null?null:{lanes:e.lanes,firstContext:e.firstContext},n.sibling=t.sibling,n.index=t.index,n.ref=t.ref,n}function _c(t,e,n,i,r,s){var o=2;if(i=t,typeof t=="function")bp(t)&&(o=1);else if(typeof t=="string")o=5;else e:switch(t){case Ks:return ns(n.children,r,s,e);case jh:o=8,r|=8;break;case Md:return t=In(12,n,e,r|2),t.elementType=Md,t.lanes=s,t;case wd:return t=In(13,n,e,r),t.elementType=wd,t.lanes=s,t;case Td:return t=In(19,n,e,r),t.elementType=Td,t.lanes=s,t;case h0:return Mu(n,r,s,e);default:if(typeof t=="object"&&t!==null)switch(t.$$typeof){case f0:o=10;break e;case d0:o=9;break e;case Xh:o=11;break e;case $h:o=14;break e;case Ji:o=16,i=null;break e}throw Error(ce(130,t==null?t:typeof t,""))}return e=In(o,n,e,r),e.elementType=t,e.type=i,e.lanes=s,e}function ns(t,e,n,i){return t=In(7,t,i,e),t.lanes=n,t}function Mu(t,e,n,i){return t=In(22,t,i,e),t.elementType=h0,t.lanes=n,t.stateNode={isHidden:!1},t}function yf(t,e,n){return t=In(6,t,null,e),t.lanes=n,t}function Sf(t,e,n){return e=In(4,t.children!==null?t.children:[],t.key,e),e.lanes=n,e.stateNode={containerInfo:t.containerInfo,pendingChildren:null,implementation:t.implementation},e}function Jw(t,e,n,i,r){this.tag=e,this.containerInfo=t,this.finishedWork=this.pingCache=this.current=this.pendingChildren=null,this.timeoutHandle=-1,this.callbackNode=this.pendingContext=this.context=null,this.callbackPriority=0,this.eventTimes=ef(0),this.expirationTimes=ef(-1),this.entangledLanes=this.finishedLanes=this.mutableReadLanes=this.expiredLanes=this.pingedLanes=this.suspendedLanes=this.pendingLanes=0,this.entanglements=ef(0),this.identifierPrefix=i,this.onRecoverableError=r,this.mutableSourceEagerHydrationData=null}function Cp(t,e,n,i,r,s,o,a,l){return t=new Jw(t,e,n,a,l),e===1?(e=1,s===!0&&(e|=8)):e=0,s=In(3,null,null,e),t.current=s,s.stateNode=t,s.memoizedState={element:i,isDehydrated:n,cache:null,transitions:null,pendingSuspenseBoundaries:null},fp(s),t}function eT(t,e,n){var i=3<arguments.length&&arguments[3]!==void 0?arguments[3]:null;return{$$typeof:qs,key:i==null?null:""+i,children:t,containerInfo:e,implementation:n}}function ry(t){if(!t)return wr;t=t._reactInternals;e:{if(Ss(t)!==t||t.tag!==1)throw Error(ce(170));var e=t;do{switch(e.tag){case 3:e=e.stateNode.context;break e;case 1:if(un(e.type)){e=e.stateNode.__reactInternalMemoizedMergedChildContext;break e}}e=e.return}while(e!==null);throw Error(ce(171))}if(t.tag===1){var n=t.type;if(un(n))return rx(t,n,e)}return e}function sy(t,e,n,i,r,s,o,a,l){return t=Cp(n,i,!0,t,r,s,o,a,l),t.context=ry(null),n=t.current,i=Qt(),r=gr(n),s=Li(i,r),s.callback=e??null,pr(n,s,r),t.current.lanes=r,Qa(t,r,i),fn(t,i),t}function wu(t,e,n,i){var r=e.current,s=Qt(),o=gr(r);return n=ry(n),e.context===null?e.context=n:e.pendingContext=n,e=Li(s,o),e.payload={element:t},i=i===void 0?null:i,i!==null&&(e.callback=i),t=pr(r,e,o),t!==null&&(qn(t,r,o,s),dc(t,r,o)),o}function Yc(t){if(t=t.current,!t.child)return null;switch(t.child.tag){case 5:return t.child.stateNode;default:return t.child.stateNode}}function Mg(t,e){if(t=t.memoizedState,t!==null&&t.dehydrated!==null){var n=t.retryLane;t.retryLane=n!==0&&n<e?n:e}}function Rp(t,e){Mg(t,e),(t=t.alternate)&&Mg(t,e)}function tT(){return null}var oy=typeof reportError=="function"?reportError:function(t){console.error(t)};function Pp(t){this._internalRoot=t}Tu.prototype.render=Pp.prototype.render=function(t){var e=this._internalRoot;if(e===null)throw Error(ce(409));wu(t,e,null,null)};Tu.prototype.unmount=Pp.prototype.unmount=function(){var t=this._internalRoot;if(t!==null){this._internalRoot=null;var e=t.containerInfo;hs(function(){wu(null,t,null,null)}),e[Oi]=null}};function Tu(t){this._internalRoot=t}Tu.prototype.unstable_scheduleHydration=function(t){if(t){var e=F0();t={blockedOn:null,target:t,priority:e};for(var n=0;n<nr.length&&e!==0&&e<nr[n].priority;n++);nr.splice(n,0,t),n===0&&z0(t)}};function Lp(t){return!(!t||t.nodeType!==1&&t.nodeType!==9&&t.nodeType!==11)}function Au(t){return!(!t||t.nodeType!==1&&t.nodeType!==9&&t.nodeType!==11&&(t.nodeType!==8||t.nodeValue!==" react-mount-point-unstable "))}function wg(){}function nT(t,e,n,i,r){if(r){if(typeof i=="function"){var s=i;i=function(){var c=Yc(o);s.call(c)}}var o=sy(e,i,t,0,null,!1,!1,"",wg);return t._reactRootContainer=o,t[Oi]=o.current,Ua(t.nodeType===8?t.parentNode:t),hs(),o}for(;r=t.lastChild;)t.removeChild(r);if(typeof i=="function"){var a=i;i=function(){var c=Yc(l);a.call(c)}}var l=Cp(t,0,!1,null,null,!1,!1,"",wg);return t._reactRootContainer=l,t[Oi]=l.current,Ua(t.nodeType===8?t.parentNode:t),hs(function(){wu(e,l,n,i)}),l}function bu(t,e,n,i,r){var s=n._reactRootContainer;if(s){var o=s;if(typeof r=="function"){var a=r;r=function(){var l=Yc(o);a.call(l)}}wu(e,o,t,r)}else o=nT(n,e,t,r,i);return Yc(o)}U0=function(t){switch(t.tag){case 3:var e=t.stateNode;if(e.current.memoizedState.isDehydrated){var n=fa(e.pendingLanes);n!==0&&(Kh(e,n|1),fn(e,yt()),!(Je&6)&&(Ro=yt()+500,Nr()))}break;case 13:hs(function(){var i=Fi(t,1);if(i!==null){var r=Qt();qn(i,t,1,r)}}),Rp(t,1)}};Zh=function(t){if(t.tag===13){var e=Fi(t,134217728);if(e!==null){var n=Qt();qn(e,t,134217728,n)}Rp(t,134217728)}};O0=function(t){if(t.tag===13){var e=gr(t),n=Fi(t,e);if(n!==null){var i=Qt();qn(n,t,e,i)}Rp(t,e)}};F0=function(){return rt};k0=function(t,e){var n=rt;try{return rt=t,e()}finally{rt=n}};Ud=function(t,e,n){switch(e){case"input":if(Cd(t,n),e=n.name,n.type==="radio"&&e!=null){for(n=t;n.parentNode;)n=n.parentNode;for(n=n.querySelectorAll("input[name="+JSON.stringify(""+e)+'][type="radio"]'),e=0;e<n.length;e++){var i=n[e];if(i!==t&&i.form===t.form){var r=vu(i);if(!r)throw Error(ce(90));m0(i),Cd(i,r)}}}break;case"textarea":v0(t,n);break;case"select":e=n.value,e!=null&&uo(t,!!n.multiple,e,!1)}};w0=wp;T0=hs;var iT={usingClientEntryPoint:!1,Events:[el,eo,vu,E0,M0,wp]},Qo={findFiberByHostInstance:Qr,bundleType:0,version:"18.3.1",rendererPackageName:"react-dom"},rT={bundleType:Qo.bundleType,version:Qo.version,rendererPackageName:Qo.rendererPackageName,rendererConfig:Qo.rendererConfig,overrideHookState:null,overrideHookStateDeletePath:null,overrideHookStateRenamePath:null,overrideProps:null,overridePropsDeletePath:null,overridePropsRenamePath:null,setErrorHandler:null,setSuspenseHandler:null,scheduleUpdate:null,currentDispatcherRef:Hi.ReactCurrentDispatcher,findHostInstanceByFiber:function(t){return t=C0(t),t===null?null:t.stateNode},findFiberByHostInstance:Qo.findFiberByHostInstance||tT,findHostInstancesForRefresh:null,scheduleRefresh:null,scheduleRoot:null,setRefreshHandler:null,getCurrentFiber:null,reconcilerVersion:"18.3.1-next-f1338f8080-20240426"};if(typeof __REACT_DEVTOOLS_GLOBAL_HOOK__<"u"){var Al=__REACT_DEVTOOLS_GLOBAL_HOOK__;if(!Al.isDisabled&&Al.supportsFiber)try{hu=Al.inject(rT),ui=Al}catch{}}wn.__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED=iT;wn.createPortal=function(t,e){var n=2<arguments.length&&arguments[2]!==void 0?arguments[2]:null;if(!Lp(e))throw Error(ce(200));return eT(t,e,null,n)};wn.createRoot=function(t,e){if(!Lp(t))throw Error(ce(299));var n=!1,i="",r=oy;return e!=null&&(e.unstable_strictMode===!0&&(n=!0),e.identifierPrefix!==void 0&&(i=e.identifierPrefix),e.onRecoverableError!==void 0&&(r=e.onRecoverableError)),e=Cp(t,1,!1,null,null,n,!1,i,r),t[Oi]=e.current,Ua(t.nodeType===8?t.parentNode:t),new Pp(e)};wn.findDOMNode=function(t){if(t==null)return null;if(t.nodeType===1)return t;var e=t._reactInternals;if(e===void 0)throw typeof t.render=="function"?Error(ce(188)):(t=Object.keys(t).join(","),Error(ce(268,t)));return t=C0(e),t=t===null?null:t.stateNode,t};wn.flushSync=function(t){return hs(t)};wn.hydrate=function(t,e,n){if(!Au(e))throw Error(ce(200));return bu(null,t,e,!0,n)};wn.hydrateRoot=function(t,e,n){if(!Lp(t))throw Error(ce(405));var i=n!=null&&n.hydratedSources||null,r=!1,s="",o=oy;if(n!=null&&(n.unstable_strictMode===!0&&(r=!0),n.identifierPrefix!==void 0&&(s=n.identifierPrefix),n.onRecoverableError!==void 0&&(o=n.onRecoverableError)),e=sy(e,null,t,1,n??null,r,!1,s,o),t[Oi]=e.current,Ua(t),i)for(t=0;t<i.length;t++)n=i[t],r=n._getVersion,r=r(n._source),e.mutableSourceEagerHydrationData==null?e.mutableSourceEagerHydrationData=[n,r]:e.mutableSourceEagerHydrationData.push(n,r);return new Tu(e)};wn.render=function(t,e,n){if(!Au(e))throw Error(ce(200));return bu(null,t,e,!1,n)};wn.unmountComponentAtNode=function(t){if(!Au(t))throw Error(ce(40));return t._reactRootContainer?(hs(function(){bu(null,null,t,!1,function(){t._reactRootContainer=null,t[Oi]=null})}),!0):!1};wn.unstable_batchedUpdates=wp;wn.unstable_renderSubtreeIntoContainer=function(t,e,n,i){if(!Au(n))throw Error(ce(200));if(t==null||t._reactInternals===void 0)throw Error(ce(38));return bu(t,e,n,!1,i)};wn.version="18.3.1-next-f1338f8080-20240426";function ay(){if(!(typeof __REACT_DEVTOOLS_GLOBAL_HOOK__>"u"||typeof __REACT_DEVTOOLS_GLOBAL_HOOK__.checkDCE!="function"))try{__REACT_DEVTOOLS_GLOBAL_HOOK__.checkDCE(ay)}catch(t){console.error(t)}}ay(),a0.exports=wn;var Cu=a0.exports;const sT=Uh(Cu);var ly,Tg=Cu;ly=Tg.createRoot,Tg.hydrateRoot;const oT={},Ag=t=>{let e;const n=new Set,i=(f,h)=>{const u=typeof f=="function"?f(e):f;if(!Object.is(u,e)){const p=e;e=h??(typeof u!="object"||u===null)?u:Object.assign({},e,u),n.forEach(v=>v(e,p))}},r=()=>e,l={setState:i,getState:r,getInitialState:()=>c,subscribe:f=>(n.add(f),()=>n.delete(f)),destroy:()=>{(oT?"production":void 0)!=="production"&&console.warn("[DEPRECATED] The `destroy` method will be unsupported in a future version. Instead use unsubscribe function returned by subscribe. Everything will be garbage-collected if store is garbage-collected."),n.clear()}},c=e=t(i,r,l);return l},aT=t=>t?Ag(t):Ag;var cy={exports:{}},uy={},fy={exports:{}},dy={};/**
 * @license React
 * use-sync-external-store-shim.production.min.js
 *
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */var Po=I;function lT(t,e){return t===e&&(t!==0||1/t===1/e)||t!==t&&e!==e}var cT=typeof Object.is=="function"?Object.is:lT,uT=Po.useState,fT=Po.useEffect,dT=Po.useLayoutEffect,hT=Po.useDebugValue;function pT(t,e){var n=e(),i=uT({inst:{value:n,getSnapshot:e}}),r=i[0].inst,s=i[1];return dT(function(){r.value=n,r.getSnapshot=e,Ef(r)&&s({inst:r})},[t,n,e]),fT(function(){return Ef(r)&&s({inst:r}),t(function(){Ef(r)&&s({inst:r})})},[t]),hT(n),n}function Ef(t){var e=t.getSnapshot;t=t.value;try{var n=e();return!cT(t,n)}catch{return!0}}function mT(t,e){return e()}var gT=typeof window>"u"||typeof window.document>"u"||typeof window.document.createElement>"u"?mT:pT;dy.useSyncExternalStore=Po.useSyncExternalStore!==void 0?Po.useSyncExternalStore:gT;fy.exports=dy;var vT=fy.exports;/**
 * @license React
 * use-sync-external-store-shim/with-selector.production.min.js
 *
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */var Ru=I,_T=vT;function xT(t,e){return t===e&&(t!==0||1/t===1/e)||t!==t&&e!==e}var yT=typeof Object.is=="function"?Object.is:xT,ST=_T.useSyncExternalStore,ET=Ru.useRef,MT=Ru.useEffect,wT=Ru.useMemo,TT=Ru.useDebugValue;uy.useSyncExternalStoreWithSelector=function(t,e,n,i,r){var s=ET(null);if(s.current===null){var o={hasValue:!1,value:null};s.current=o}else o=s.current;s=wT(function(){function l(p){if(!c){if(c=!0,f=p,p=i(p),r!==void 0&&o.hasValue){var v=o.value;if(r(v,p))return h=v}return h=p}if(v=h,yT(f,p))return v;var g=i(p);return r!==void 0&&r(v,g)?v:(f=p,h=g)}var c=!1,f,h,u=n===void 0?null:n;return[function(){return l(e())},u===null?void 0:function(){return l(u())}]},[e,n,i,r]);var a=ST(t,s[0],s[1]);return MT(function(){o.hasValue=!0,o.value=a},[a]),TT(a),a};cy.exports=uy;var AT=cy.exports;const bT=Uh(AT),hy={},{useDebugValue:CT}=Bh,{useSyncExternalStoreWithSelector:RT}=bT;let bg=!1;const PT=t=>t;function LT(t,e=PT,n){(hy?"production":void 0)!=="production"&&n&&!bg&&(console.warn("[DEPRECATED] Use `createWithEqualityFn` instead of `create` or use `useStoreWithEqualityFn` instead of `useStore`. They can be imported from 'zustand/traditional'. https://github.com/pmndrs/zustand/discussions/1937"),bg=!0);const i=RT(t.subscribe,t.getState,t.getServerState||t.getInitialState,e,n);return CT(i),i}const Cg=t=>{(hy?"production":void 0)!=="production"&&typeof t!="function"&&console.warn("[DEPRECATED] Passing a vanilla store will be unsupported in a future version. Instead use `import { useStore } from 'zustand'`.");const e=typeof t=="function"?aT(t):t,n=(i,r)=>LT(e,i,r);return Object.assign(n,e),n},NT=t=>t?Cg(t):Cg,nt=NT(()=>({linkUp:!1,lost:!0,rtt:null,gate:void 0,gateSince:null,active:null,health:{},session:{live:!1,busy:null},setup:{settings:{},brains:[],poses:{}},personas:[],roles:[],scenarios:[],llmUrl:"the LLM server",model:null,startJoints:null,logPath:"",screen:py(),convVersion:0,logVersion:0,holding:{A:!1,B:!1,C:!1}})),ei=nt.getState,rn=nt.setState;function py(){const t=location.hash.slice(1);return t==="setup"?"Setup":t==="system"?"System":"Operate"}function is(t){rn({screen:t});try{history.replaceState(null,"","#"+t.toLowerCase())}catch{}}addEventListener("hashchange",()=>rn({screen:py()}));const Jo=[];let Np=0;function my(t){const e=Date.now()/1e3;for(Jo.push([e,t-e]);Jo.length&&e-Jo[0][0]>30;)Jo.shift();Np=Math.max(...Jo.map(n=>n[1]))}const nl=()=>Date.now()/1e3+Np,DT=t=>(t-Np)*1e3,an={get(t,e){try{const n=localStorage.getItem("v2:"+t);return n===null?e:JSON.parse(n)}catch{return e}},set(t,e){try{localStorage.setItem("v2:"+t,JSON.stringify(e))}catch{}}},Rg=400,IT=3e3;let UT=1;const Te={items:[],log:[],segs:[],phase:"idle",live:{persona:null,role:null,vocabN:null},errN:0,heard:new Set,mic:null,front:null,frontAt:0};let Cn=null,Zi=null,$s=null,bl=null,ea=null,Mf=!1,zr=[],Wa=null,wf=!1,Tf=!1,Af=0;function qc(t,e){wf||=t,Tf||=e,!Af&&(Af=requestAnimationFrame(()=>{Af=0;const n=ei();rn({convVersion:n.convVersion+(wf?1:0),logVersion:n.logVersion+(Tf?1:0)}),wf=Tf=!1}))}function ha(t,e,n={}){const i={id:UT++,kind:t,text:e,chips:[],...n};return Te.items.push(i),Te.items.length>Rg&&Te.items.splice(0,Te.items.length-Rg),i}const mi=(t,...e)=>{t&&t.chips.push(...e.map(n=>typeof n=="string"?{t:n}:n))},ji=(t,e,n,i=!1)=>ha(i?"err":t==="tools"?"tools":"sys",e,{label:t,ts:n}),Cl=t=>[...Te.segs].reverse().find(e=>e.k===t&&e.b==null);function Si(t){Te.phase=t}function gy(t,e){return t&&((t.words_by_role||{})[e||""]||t.words)||[]}function ph(){const t=ei().personas.find(n=>n.id===Te.live.persona),e=gy(t,Te.live.role).filter(Boolean).sort((n,i)=>i.length-n.length);Wa=e.length?new RegExp("\\b("+e.map(n=>n.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")).join("|")+")\\b","gi"):null}function OT(t){if(!Wa)return[{t,hit:!1}];const e=[];let n=0;for(const i of t.matchAll(Wa))i.index>n&&e.push({t:t.slice(n,i.index),hit:!1}),e.push({t:i[0],hit:!0}),n=i.index+i[0].length;return n<t.length&&e.push({t:t.slice(n),hit:!1}),e}function Pg(t){if(Wa)for(const e of t.matchAll(Wa))Te.heard.add(e[0].toLowerCase())}function vy(){Te.items=[],Te.segs=[],Te.heard=new Set,Cn=Zi=$s=null}function Lg(t,e){Te.log.push(t),Te.log.length>IT&&Te.log.shift();let n=!1;t.lvl==="error"&&(Te.errN++,ji("error",t.msg,t.ts,!0),n=!0);const i=t.ev;if(!i){qc(n,!0);return}const r=t.at||nl(),s=(t.ts||"").slice(0,8);switch(n=!0,i.k){case"persona":vy(),Te.live.persona=i.persona,Te.live.role=i.role,ph(),ji("persona",`${i.persona} · ${i.role}${i.scenario&&i.scenario!=="live"?" · "+i.scenario:""}${i.brain==="tools"?" · tool brain":""}`,s);break;case"calls":(i.calls||[]).length&&ji("tools",i.calls.join("  ·  ")+(i.early_ms?`  (started ${i.early_ms} ms early)`:""),s),$s&&i.early_ms&&mi($s,`prefetch +${i.early_ms}ms`);break;case"vocab":Te.live.vocabN=i.n;break;case"speech":Te.segs.push({k:"c",a:r,b:null}),Si("customer"),Cn||(Cn=ha("partial","…"));break;case"partial":Cn||(Cn=ha("partial","")),Cn.text=i.text||"…";break;case"endturn":{const o=Cl("c");o&&(o.b=r),Si("thinking");break}case"heard":{const o=Cl("c");if(o&&(o.b=r),Cn&&(Te.items=Te.items.filter(a=>a!==Cn),Cn=null),!i.text){Si("idle");break}Pg(i.text),$s=ha("cust",i.text),mi($s,`stt ${i.ms|0}ms`,...i.lag_s!=null?[`lag ${Math.round(i.lag_s*1e3)}ms`]:[]),Si("thinking");break}case"recheck":ji("recheck",`${JSON.stringify(i.from)} → ${JSON.stringify(i.to)} ${i.why}`,s),i.kept||mi($s,"re-checked");break;case"gap":zr.push(i.ms),n=!1;break;case"replywav":mi(Zi,{t:`▶ as played ${i.s.toFixed(1)}s`,cls:"play",src:"/replies/"+i.name});break;case"skip":Cn&&(Te.items=Te.items.filter(o=>o!==Cn),Cn=null),ji("skip",i.why,s),Te.phase!=="speaking"&&Si("idle");break;case"speaking":bl=i.first_s,ea=null,Mf=!0,zr=[],Te.segs.push({k:"p",a:r,b:null}),Si("speaking");break;case"reply":{Pg(i.text),Zi=ha("bot",i.text),mi(Zi,...bl!=null?[`first audio ${bl.toFixed(2)}s`]:[],`llm ${i.ms|0}ms`),zr.length&&mi(Zi,{t:`stutter: ${zr.length} gap${zr.length>1?"s":""} · ${zr.reduce((a,l)=>a+l,0)} ms silent`,cls:"warn"});const o=ei().health;e&&o.gpu&&o.gpu.pct>85&&mi(Zi,{t:`GPU ${o.gpu.pct}% busy`,cls:"warn"}),ea&&mi(Zi,...ea),zr=[],bl=null,ea=null,Mf=!1;break}case"done":{const o=Cl("p");o&&(o.b=r),Si("idle");break}case"cut":{const o=[{t:"barge-in",cls:"warn"},{t:i.heard?`cut after ${JSON.stringify(i.heard.split(" ").slice(-3).join(" "))}`:"cut before any word"}];Mf?ea=o:mi(Zi,...o);const a=Cl("p");a&&(a.b=r),Te.segs.push({k:"x",a:r}),Si("idle"),ji("barge",`cut after ${i.after_s}s`,s);break}case"barge":/over the robot/.test(i.msg)&&Te.segs.push({k:"x",a:r}),ji("barge",i.msg,s);break;case"lag":ji("lag",i.msg,s);break;case"mic":Te.mic={db:i.rms>0?20*Math.log10(i.rms):-99,p:i.p??0};break;case"front":Te.front={...Te.front||{},...i},Te.frontAt=r;break;default:n=!1}for(;Te.segs.length>200;)Te.segs.shift();qc(n,!0)}const mh={line:Lg,history(t){vy(),Te.log=[],Te.errN=0,Te.phase="idle";const e=[...t].reverse().find(n=>n.ev&&n.ev.k==="persona");e&&(Te.live.persona=e.ev.persona,Te.live.role=e.ev.role,ph());for(const n of t)Lg(n,!1);Si("idle"),qc(!0,!0)},persona(){ph(),qc(!0,!1)}},FT=`let ws,open=false;
function connect(url){ws=new WebSocket(url);
  ws.onopen=()=>{open=true;postMessage({t:'_open'})};
  ws.onmessage=e=>postMessage(e.data);
  ws.onclose=()=>{const was=open;open=false;postMessage({t:'_close'});setTimeout(()=>connect(url),was?200:1000)}}
setInterval(()=>{if(open)ws.send(JSON.stringify({cmd:'hb',ts:Date.now()}))},100);
onmessage=e=>{if(e.data.url)connect(e.data.url);else if(open)ws.send(JSON.stringify(e.data))};`,Dp=new Worker(URL.createObjectURL(new Blob([FT],{type:"text/javascript"})));Dp.postMessage({url:(location.protocol==="https:"?"wss://":"ws://")+location.host+"/ws"});const Kc=t=>Dp.postMessage(typeof t=="string"?{cmd:t}:t);let _y=0;const Ip=()=>!ei().linkUp||performance.now()-_y>1e3;Dp.onmessage=t=>{const e=typeof t.data=="string"?JSON.parse(t.data):t.data;switch(_y=performance.now(),e.t){case"_open":rn({linkUp:!0});break;case"_close":rn({linkUp:!1});break;case"pong":rn({rtt:Date.now()-e.ts});break;case"gate":my(e.now),rn({gate:e.state,gateSince:e.since||null,active:e.active||null});break;case"hello":kT(e);break;case"health":rn({health:e});break;case"session":rn({session:e});break;case"setup":rn({setup:e,startJoints:e.start_joints||null});break;case"personas":rn({personas:e.personas||[]}),mh.persona();break;case"log":mh.line(e.line,!0);break}xy()};function xy(){const t=Ip();t!==ei().lost&&rn({lost:t})}setInterval(xy,200);function kT(t){my(t.now),rn({gate:t.state,personas:t.personas||[],roles:t.roles||[],scenarios:t.scenarios||[],llmUrl:t.llm||"the LLM server",startJoints:t.start_joints||null,model:t.model||null,logPath:t.log_path||""}),mh.history(t.lines||[])}const Ng=["head","left","right","depth","stereo_l","stereo_r","lidar_f","lidar_b"];let zT=class{up=!1;names=null;q=null;qAt=0;odom=null;cams=Object.fromEntries(Ng.map(e=>[e,{busy:!1,pending:null,bmp:null,times:[],age:null}]));ws=null;sent="";wants=new Map;on={q:new Set,names:new Set,odom:new Set,frame:new Set};connect(){const e=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/feed");e.binaryType="arraybuffer",this.ws=e,e.onopen=()=>{this.up=!0,this.sent="",this.update()},e.onclose=()=>{this.up=!1,this.ws=null,setTimeout(()=>this.connect(),1e3)},e.onmessage=n=>{if(typeof n.data!="string"){this.onFrame(n.data);return}const i=JSON.parse(n.data);i.t==="q"?(this.q=i.q,this.qAt=performance.now(),this.on.q.forEach(r=>r())):i.t==="names"?(this.names=i.joints,this.on.names.forEach(r=>r())):i.t==="odom"&&(this.odom=i,this.on.odom.forEach(r=>r()))}}want(e){const n=Symbol();return this.wants.set(n,e),this.update(),()=>{this.wants.delete(n),this.update()}}update(){const e={hz:0,cams:{},depth:0,odom:!1};if(document.visibilityState==="visible")for(const i of this.wants.values()){const r=i();e.hz=Math.max(e.hz,r.hz||0),e.depth=Math.max(e.depth,r.depth||0),e.odom||=!!r.odom;for(const[s,o]of Object.entries(r.cams||{}))e.cams[s]=Math.max(e.cams[s]||0,o)}const n=JSON.stringify(e);n===this.sent||!this.up||!this.ws||(this.sent=n,this.ws.send(JSON.stringify({want:e})))}sub(e,n){return this.on[e].add(n),()=>{this.on[e].delete(n)}}subFrame(e){return this.on.frame.add(e),()=>{this.on.frame.delete(e)}}armsNow(){if(!this.names||!this.q||performance.now()-this.qAt>5e3)return null;const e={};return this.names.forEach((n,i)=>{e[n]=this.q[i]}),e}fps(e){const n=this.cams[e].times;return n.length>1?(n.length-1)*1e3/(n[n.length-1]-n[0]):0}fresh(e,n=2e3){const i=this.cams[e].times;return!!i.length&&performance.now()-i[i.length-1]<n}onFrame(e){const n=new DataView(e),i=Ng[n.getUint8(0)];if(!i||n.getUint8(21)===2)return;const r=this.cams[i];r.pending=e,r.busy||this.drawNext(i)}async drawNext(e){const n=this.cams[e],i=n.pending;if(n.pending=null,!!i){n.busy=!0;try{const r=new DataView(i),s=Number(r.getBigUint64(1,!0))/1e9,o=r.getUint16(17,!0),a=r.getUint16(19,!0),c=r.getUint8(21)===0?await createImageBitmap(new Blob([new Uint8Array(i,22)],{type:"image/jpeg"})):await createImageBitmap(GT(new Uint16Array(i,22,o*a),o,a));n.bmp?.close(),n.bmp=c;const f=performance.now();for(n.times.push(f);n.times.length&&f-n.times[0]>2e3;)n.times.shift();n.age=Math.round((nl()-s)*1e3),this.on.frame.forEach(h=>h(e))}catch{}n.busy=!1,n.pending&&this.drawNext(e)}}},ta=null;function BT(){const t=new Uint8ClampedArray(1024);for(let e=0;e<256;e++){const n=e/255,i=34.61+n*(1172.33+n*(-10793.56+n*(33300.12+n*(-38394.49+n*14825.05)))),r=23.31+n*(557.33+n*(1225.33+n*(-3574.96+n*(1073.77+n*707.56)))),s=27.2+n*(3211.1+n*(-15327.97+n*(27814+n*(-22569.18+n*6838.66))));t.set([i,r,s,255],e*4)}return t}const Dg=300,HT=3e3;function GT(t,e,n){const i=new ImageData(e,n),r=i.data;ta=ta||BT();for(let s=0;s<t.length;s++){const o=t[s];if(!o){r[s*4+3]=0;continue}const a=Math.max(0,Math.min(255,(o-Dg)*255/(HT-Dg)|0))*4;r[s*4]=ta[a],r[s*4+1]=ta[a+1],r[s*4+2]=ta[a+2],r[s*4+3]=255}return i}const ht=new zT;ht.connect();setInterval(()=>ht.update(),500);document.addEventListener("visibilitychange",()=>ht.update());const Up=["A","B","C"],VT={A:"Space",B:"R",C:"E"},WT={A:"PAUSE",B:"RESET",C:"END SESSION"},jT={off:"",start:"START",pause:"PAUSE",reset:"RESET",resume:"RESUME",end:"END SESSION"},yy={start:!0,reset:!0,resume:!0,end:!0};function Op(t){const{gate:e,session:n}=ei(),i=Ip(),r=e?e[0]:null,s=!!n.homing;return i||e===void 0?"off":t==="A"?r==="stop"?"off":r==="pause"?"resume":r==="start"?s?"off":"start":"pause":t==="B"?r&&!s?"reset":"off":n.live&&!n.busy?"end":"off"}let Zc=null;const gh=t=>{Zc=t},_r={A:null,B:null,C:null};function vh(t,e){rn({holding:{...ei().holding,[t]:e}})}function Ta(t){const e=Op(t);if(e!=="off"){if(!yy[e]){Kc(e);return}_r[t]||(vh(t,!0),_r[t]={mode:e,t:window.setTimeout(()=>{_r[t]=null,vh(t,!1),t==="C"&&(Zc="Setup"),Kc(e)},1e3)})}}function Ni(t){for(const e of t?[t]:Up)_r[e]&&(clearTimeout(_r[e].t),_r[e]=null),ei().holding[e]&&vh(e,!1)}nt.subscribe(()=>{for(const t of Up)_r[t]&&_r[t].mode!==Op(t)&&Ni(t)});addEventListener("blur",()=>Ni());function Rl(){const t=ei().gateSince;if(!t)return"";const e=Math.max(0,Math.round(nl()-t));return` ${Math.floor(e/60)}:${String(e%60).padStart(2,"0")}`}function XT(){const{gate:t,active:e,session:n}=ei(),i=Ip(),r=t?t[0]:null,s=t?t[1]:"",o=n.homing,a=n.start_pose||"default",l=i?"⚠":r==="pause"?"❚❚":r==="stop"?"■":r==="start"?"○":t===void 0?"…":e?"▶":"●",c=i?t===void 0?"CONNECTING":"LINK LOST":r==="pause"?`PAUSED${Rl()} · ${s}`:r==="stop"?`STOPPED${Rl()} · ${s}`:r==="start"?"READY · "+(o||s.replace(/^at start pose.*/,`at '${a}'`)):o?"RESETTING · "+o:e?"MOVING · "+e.replace(/\.py$/,""):"IDLE",f=i?t===void 0?"":"LINK LOST: the robot stopped itself (no heartbeat for 0.5 s). Reconnecting… then hold RESET (R).":r==="pause"?`PAUSED${Rl()} (${s}): arms hold their pose. Hold Space to resume, hold R to cancel the task, hold E to end the session.`:r==="stop"?`STOPPED${Rl()} (${s}): motion halted; the robot stays where it is. Hold RESET (R) 1 s to drive the arms to the start pose.`:r==="start"?o?`READY: ${o}…`:/^at start pose/.test(s)?`READY: the arms are at start pose '${a}'. Hold Space 1 s to START.`:`READY (${s}): hold Space 1 s to START; it checks the arms are at start pose '${a}' first. Hold R to drive them there.`:o?`RESETTING: ${o} '${a}'. Space pauses it; it waits in START when it gets there.`:"";return{shape:l,text:c,title:f}}function $T(t){const{gate:e,session:n}=ei(),i=e?e[0]:null,r=n.start_pose||"default";return{pause:"PAUSE: arms hold their pose (Space)",resume:"Hold 1 s (or hold Space): the task carries on",start:`Hold 1 s (or hold Space): start; only with the arms at start pose '${r}'`,reset:`Hold 1 s (or hold R): ${i==="pause"?"cancel the paused task, ":""}drive the arms to start pose '${r}', then wait for START`,end:"Hold 1 s (or hold E): stop all motion (latched), stop the voice loop, save the session",off:""}[t]}const _h=t=>{const e=t;return!!e&&!e.readOnly&&(e.isContentEditable||/^(INPUT|TEXTAREA|SELECT)$/.test(e.tagName))},xc=[];function il(t){return xc.push(t),()=>{xc.splice(xc.indexOf(t),1)}}addEventListener("keydown",t=>{if(t.code==="Space"){if(_h(t.target))return;t.preventDefault(),t.repeat||Ta("A");return}if(_h(t.target)||t.ctrlKey||t.metaKey||t.altKey)return;const e=t.key.toLowerCase();if(e==="r"){t.repeat||Ta("B");return}if(e==="e"){t.repeat||Ta("C");return}if(e==="s")return is("Setup");if(e==="o")return is("Operate");if(e==="y")return is("System");for(const n of[...xc].reverse())if(n(e,t))return});addEventListener("keyup",t=>{if(_h(t.target))return;const e=t.key.toLowerCase();t.code==="Space"?(t.preventDefault(),Ni("A")):e==="r"?Ni("B"):e==="e"&&Ni("C")},!0);function xr(t,e,{checkForDefaultPrevented:n=!0}={}){return function(r){if(t?.(r),n===!1||!r.defaultPrevented)return e?.(r)}}function YT(t,e){typeof t=="function"?t(e):t!=null&&(t.current=e)}function Sy(...t){return e=>t.forEach(n=>YT(n,e))}function Dr(...t){return I.useCallback(Sy(...t),t)}function qT(t,e=[]){let n=[];function i(s,o){const a=I.createContext(o),l=n.length;n=[...n,o];const c=h=>{const{scope:u,children:p,...v}=h,g=u?.[t]?.[l]||a,m=I.useMemo(()=>v,Object.values(v));return C.jsx(g.Provider,{value:m,children:p})};c.displayName=s+"Provider";function f(h,u){const p=u?.[t]?.[l]||a,v=I.useContext(p);if(v)return v;if(o!==void 0)return o;throw new Error(`\`${h}\` must be used within \`${s}\``)}return[c,f]}const r=()=>{const s=n.map(o=>I.createContext(o));return function(a){const l=a?.[t]||s;return I.useMemo(()=>({[`__scope${t}`]:{...a,[t]:l}}),[a,l])}};return r.scopeName=t,[i,KT(r,...e)]}function KT(...t){const e=t[0];if(t.length===1)return e;const n=()=>{const i=t.map(r=>({useScope:r(),scopeName:r.scopeName}));return function(s){const o=i.reduce((a,{useScope:l,scopeName:c})=>{const h=l(s)[`__scope${c}`];return{...a,...h}},{});return I.useMemo(()=>({[`__scope${e.scopeName}`]:o}),[o])}};return n.scopeName=e.scopeName,n}var Fp=I.forwardRef((t,e)=>{const{children:n,...i}=t,r=I.Children.toArray(n),s=r.find(QT);if(s){const o=s.props.children,a=r.map(l=>l===s?I.Children.count(o)>1?I.Children.only(null):I.isValidElement(o)?o.props.children:null:l);return C.jsx(xh,{...i,ref:e,children:I.isValidElement(o)?I.cloneElement(o,void 0,a):null})}return C.jsx(xh,{...i,ref:e,children:n})});Fp.displayName="Slot";var xh=I.forwardRef((t,e)=>{const{children:n,...i}=t;if(I.isValidElement(n)){const r=eA(n);return I.cloneElement(n,{...JT(i,n.props),ref:e?Sy(e,r):r})}return I.Children.count(n)>1?I.Children.only(null):null});xh.displayName="SlotClone";var ZT=({children:t})=>C.jsx(C.Fragment,{children:t});function QT(t){return I.isValidElement(t)&&t.type===ZT}function JT(t,e){const n={...e};for(const i in e){const r=t[i],s=e[i];/^on[A-Z]/.test(i)?r&&s?n[i]=(...a)=>{s(...a),r(...a)}:r&&(n[i]=r):i==="style"?n[i]={...r,...s}:i==="className"&&(n[i]=[r,s].filter(Boolean).join(" "))}return{...t,...n}}function eA(t){let e=Object.getOwnPropertyDescriptor(t.props,"ref")?.get,n=e&&"isReactWarning"in e&&e.isReactWarning;return n?t.ref:(e=Object.getOwnPropertyDescriptor(t,"ref")?.get,n=e&&"isReactWarning"in e&&e.isReactWarning,n?t.props.ref:t.props.ref||t.ref)}var tA=["a","button","div","form","h2","h3","img","input","label","li","nav","ol","p","span","svg","ul"],Gi=tA.reduce((t,e)=>{const n=I.forwardRef((i,r)=>{const{asChild:s,...o}=i,a=s?Fp:e;return typeof window<"u"&&(window[Symbol.for("radix-ui")]=!0),C.jsx(a,{...o,ref:r})});return n.displayName=`Primitive.${e}`,{...t,[e]:n}},{});function nA(t,e){t&&Cu.flushSync(()=>t.dispatchEvent(e))}function Tr(t){const e=I.useRef(t);return I.useEffect(()=>{e.current=t}),I.useMemo(()=>(...n)=>e.current?.(...n),[])}function iA(t,e=globalThis?.document){const n=Tr(t);I.useEffect(()=>{const i=r=>{r.key==="Escape"&&n(r)};return e.addEventListener("keydown",i,{capture:!0}),()=>e.removeEventListener("keydown",i,{capture:!0})},[n,e])}var rA="DismissableLayer",yh="dismissableLayer.update",sA="dismissableLayer.pointerDownOutside",oA="dismissableLayer.focusOutside",Ig,Ey=I.createContext({layers:new Set,layersWithOutsidePointerEventsDisabled:new Set,branches:new Set}),My=I.forwardRef((t,e)=>{const{disableOutsidePointerEvents:n=!1,onEscapeKeyDown:i,onPointerDownOutside:r,onFocusOutside:s,onInteractOutside:o,onDismiss:a,...l}=t,c=I.useContext(Ey),[f,h]=I.useState(null),u=f?.ownerDocument??globalThis?.document,[,p]=I.useState({}),v=Dr(e,y=>h(y)),g=Array.from(c.layers),[m]=[...c.layersWithOutsidePointerEventsDisabled].slice(-1),d=g.indexOf(m),x=f?g.indexOf(f):-1,_=c.layersWithOutsidePointerEventsDisabled.size>0,S=x>=d,A=cA(y=>{const D=y.target,M=[...c.branches].some(T=>T.contains(D));!S||M||(r?.(y),o?.(y),y.defaultPrevented||a?.())},u),E=uA(y=>{const D=y.target;[...c.branches].some(T=>T.contains(D))||(s?.(y),o?.(y),y.defaultPrevented||a?.())},u);return iA(y=>{x===c.layers.size-1&&(i?.(y),!y.defaultPrevented&&a&&(y.preventDefault(),a()))},u),I.useEffect(()=>{if(f)return n&&(c.layersWithOutsidePointerEventsDisabled.size===0&&(Ig=u.body.style.pointerEvents,u.body.style.pointerEvents="none"),c.layersWithOutsidePointerEventsDisabled.add(f)),c.layers.add(f),Ug(),()=>{n&&c.layersWithOutsidePointerEventsDisabled.size===1&&(u.body.style.pointerEvents=Ig)}},[f,u,n,c]),I.useEffect(()=>()=>{f&&(c.layers.delete(f),c.layersWithOutsidePointerEventsDisabled.delete(f),Ug())},[f,c]),I.useEffect(()=>{const y=()=>p({});return document.addEventListener(yh,y),()=>document.removeEventListener(yh,y)},[]),C.jsx(Gi.div,{...l,ref:v,style:{pointerEvents:_?S?"auto":"none":void 0,...t.style},onFocusCapture:xr(t.onFocusCapture,E.onFocusCapture),onBlurCapture:xr(t.onBlurCapture,E.onBlurCapture),onPointerDownCapture:xr(t.onPointerDownCapture,A.onPointerDownCapture)})});My.displayName=rA;var aA="DismissableLayerBranch",lA=I.forwardRef((t,e)=>{const n=I.useContext(Ey),i=I.useRef(null),r=Dr(e,i);return I.useEffect(()=>{const s=i.current;if(s)return n.branches.add(s),()=>{n.branches.delete(s)}},[n.branches]),C.jsx(Gi.div,{...t,ref:r})});lA.displayName=aA;function cA(t,e=globalThis?.document){const n=Tr(t),i=I.useRef(!1),r=I.useRef(()=>{});return I.useEffect(()=>{const s=a=>{if(a.target&&!i.current){let l=function(){wy(sA,n,c,{discrete:!0})};const c={originalEvent:a};a.pointerType==="touch"?(e.removeEventListener("click",r.current),r.current=l,e.addEventListener("click",r.current,{once:!0})):l()}else e.removeEventListener("click",r.current);i.current=!1},o=window.setTimeout(()=>{e.addEventListener("pointerdown",s)},0);return()=>{window.clearTimeout(o),e.removeEventListener("pointerdown",s),e.removeEventListener("click",r.current)}},[e,n]),{onPointerDownCapture:()=>i.current=!0}}function uA(t,e=globalThis?.document){const n=Tr(t),i=I.useRef(!1);return I.useEffect(()=>{const r=s=>{s.target&&!i.current&&wy(oA,n,{originalEvent:s},{discrete:!1})};return e.addEventListener("focusin",r),()=>e.removeEventListener("focusin",r)},[e,n]),{onFocusCapture:()=>i.current=!0,onBlurCapture:()=>i.current=!1}}function Ug(){const t=new CustomEvent(yh);document.dispatchEvent(t)}function wy(t,e,n,{discrete:i}){const r=n.originalEvent.target,s=new CustomEvent(t,{bubbles:!1,cancelable:!0,detail:n});e&&r.addEventListener(t,e,{once:!0}),i?nA(r,s):r.dispatchEvent(s)}var bf=0;function fA(){I.useEffect(()=>{const t=document.querySelectorAll("[data-radix-focus-guard]");return document.body.insertAdjacentElement("afterbegin",t[0]??Og()),document.body.insertAdjacentElement("beforeend",t[1]??Og()),bf++,()=>{bf===1&&document.querySelectorAll("[data-radix-focus-guard]").forEach(e=>e.remove()),bf--}},[])}function Og(){const t=document.createElement("span");return t.setAttribute("data-radix-focus-guard",""),t.tabIndex=0,t.style.outline="none",t.style.opacity="0",t.style.position="fixed",t.style.pointerEvents="none",t}var Cf="focusScope.autoFocusOnMount",Rf="focusScope.autoFocusOnUnmount",Fg={bubbles:!1,cancelable:!0},dA="FocusScope",Ty=I.forwardRef((t,e)=>{const{loop:n=!1,trapped:i=!1,onMountAutoFocus:r,onUnmountAutoFocus:s,...o}=t,[a,l]=I.useState(null),c=Tr(r),f=Tr(s),h=I.useRef(null),u=Dr(e,g=>l(g)),p=I.useRef({paused:!1,pause(){this.paused=!0},resume(){this.paused=!1}}).current;I.useEffect(()=>{if(i){let g=function(_){if(p.paused||!a)return;const S=_.target;a.contains(S)?h.current=S:Qi(h.current,{select:!0})},m=function(_){if(p.paused||!a)return;const S=_.relatedTarget;S!==null&&(a.contains(S)||Qi(h.current,{select:!0}))},d=function(_){if(document.activeElement===document.body)for(const A of _)A.removedNodes.length>0&&Qi(a)};document.addEventListener("focusin",g),document.addEventListener("focusout",m);const x=new MutationObserver(d);return a&&x.observe(a,{childList:!0,subtree:!0}),()=>{document.removeEventListener("focusin",g),document.removeEventListener("focusout",m),x.disconnect()}}},[i,a,p.paused]),I.useEffect(()=>{if(a){zg.add(p);const g=document.activeElement;if(!a.contains(g)){const d=new CustomEvent(Cf,Fg);a.addEventListener(Cf,c),a.dispatchEvent(d),d.defaultPrevented||(hA(_A(Ay(a)),{select:!0}),document.activeElement===g&&Qi(a))}return()=>{a.removeEventListener(Cf,c),setTimeout(()=>{const d=new CustomEvent(Rf,Fg);a.addEventListener(Rf,f),a.dispatchEvent(d),d.defaultPrevented||Qi(g??document.body,{select:!0}),a.removeEventListener(Rf,f),zg.remove(p)},0)}}},[a,c,f,p]);const v=I.useCallback(g=>{if(!n&&!i||p.paused)return;const m=g.key==="Tab"&&!g.altKey&&!g.ctrlKey&&!g.metaKey,d=document.activeElement;if(m&&d){const x=g.currentTarget,[_,S]=pA(x);_&&S?!g.shiftKey&&d===S?(g.preventDefault(),n&&Qi(_,{select:!0})):g.shiftKey&&d===_&&(g.preventDefault(),n&&Qi(S,{select:!0})):d===x&&g.preventDefault()}},[n,i,p.paused]);return C.jsx(Gi.div,{tabIndex:-1,...o,ref:u,onKeyDown:v})});Ty.displayName=dA;function hA(t,{select:e=!1}={}){const n=document.activeElement;for(const i of t)if(Qi(i,{select:e}),document.activeElement!==n)return}function pA(t){const e=Ay(t),n=kg(e,t),i=kg(e.reverse(),t);return[n,i]}function Ay(t){const e=[],n=document.createTreeWalker(t,NodeFilter.SHOW_ELEMENT,{acceptNode:i=>{const r=i.tagName==="INPUT"&&i.type==="hidden";return i.disabled||i.hidden||r?NodeFilter.FILTER_SKIP:i.tabIndex>=0?NodeFilter.FILTER_ACCEPT:NodeFilter.FILTER_SKIP}});for(;n.nextNode();)e.push(n.currentNode);return e}function kg(t,e){for(const n of t)if(!mA(n,{upTo:e}))return n}function mA(t,{upTo:e}){if(getComputedStyle(t).visibility==="hidden")return!0;for(;t;){if(e!==void 0&&t===e)return!1;if(getComputedStyle(t).display==="none")return!0;t=t.parentElement}return!1}function gA(t){return t instanceof HTMLInputElement&&"select"in t}function Qi(t,{select:e=!1}={}){if(t&&t.focus){const n=document.activeElement;t.focus({preventScroll:!0}),t!==n&&gA(t)&&e&&t.select()}}var zg=vA();function vA(){let t=[];return{add(e){const n=t[0];e!==n&&n?.pause(),t=Bg(t,e),t.unshift(e)},remove(e){t=Bg(t,e),t[0]?.resume()}}}function Bg(t,e){const n=[...t],i=n.indexOf(e);return i!==-1&&n.splice(i,1),n}function _A(t){return t.filter(e=>e.tagName!=="A")}var ps=globalThis?.document?I.useLayoutEffect:()=>{},xA=Hh.useId||(()=>{}),yA=0;function SA(t){const[e,n]=I.useState(xA());return ps(()=>{n(i=>i??String(yA++))},[t]),t||(e?`radix-${e}`:"")}const EA=["top","right","bottom","left"],Ar=Math.min,Di=Math.max,Qc=Math.round,Pl=Math.floor,Ii=t=>({x:t,y:t}),MA={left:"right",right:"left",bottom:"top",top:"bottom"};function by(t,e,n){return Di(t,Ar(e,n))}function zi(t,e){return typeof t=="function"?t(e):t}function br(t){return t.split("-")[0]}function Bo(t){return t.split("-")[1]}function kp(t){return t==="x"?"y":"x"}function zp(t){return t==="y"?"height":"width"}function li(t){const e=t[0];return e==="t"||e==="b"?"y":"x"}function Bp(t){return kp(li(t))}function wA(t,e,n){n===void 0&&(n=!1);const i=Bo(t),r=Bp(t),s=zp(r);let o=r==="x"?i===(n?"end":"start")?"right":"left":i==="start"?"bottom":"top";return e.reference[s]>e.floating[s]&&(o=Jc(o)),[o,Jc(o)]}function TA(t){const e=Jc(t);return[Sh(t),e,Sh(e)]}function Sh(t){return t.includes("start")?t.replace("start","end"):t.replace("end","start")}const Hg=["left","right"],Gg=["right","left"],AA=["top","bottom"],bA=["bottom","top"];function CA(t,e,n){switch(t){case"top":case"bottom":return n?e?Gg:Hg:e?Hg:Gg;case"left":case"right":return e?AA:bA;default:return[]}}function RA(t,e,n,i){const r=Bo(t);let s=CA(br(t),n==="start",i);return r&&(s=s.map(o=>o+"-"+r),e&&(s=s.concat(s.map(Sh)))),s}function Jc(t){const e=br(t);return MA[e]+t.slice(e.length)}function PA(t){var e,n,i,r;return{top:(e=t.top)!=null?e:0,right:(n=t.right)!=null?n:0,bottom:(i=t.bottom)!=null?i:0,left:(r=t.left)!=null?r:0}}function Cy(t){return typeof t!="number"?PA(t):{top:t,right:t,bottom:t,left:t}}function eu(t){const{x:e,y:n,width:i,height:r}=t;return{width:i,height:r,top:n,left:e,right:e+i,bottom:n+r,x:e,y:n}}function Vg(t,e,n){let{reference:i,floating:r}=t;const s=li(e),o=Bp(e),a=zp(o),l=br(e),c=s==="y",f=i.x+i.width/2-r.width/2,h=i.y+i.height/2-r.height/2,u=i[a]/2-r[a]/2;let p;switch(l){case"top":p={x:f,y:i.y-r.height};break;case"bottom":p={x:f,y:i.y+i.height};break;case"right":p={x:i.x+i.width,y:h};break;case"left":p={x:i.x-r.width,y:h};break;default:p={x:i.x,y:i.y}}const v=Bo(e);return v&&(p[o]+=u*(v==="end"?1:-1)*(n&&c?-1:1)),p}async function LA(t,e){var n;e===void 0&&(e={});const{x:i,y:r,platform:s,rects:o,elements:a,strategy:l}=t,{boundary:c="clippingAncestors",rootBoundary:f="viewport",elementContext:h="floating",altBoundary:u=!1,padding:p=0}=zi(e,t),v=Cy(p),m=a[u?h==="floating"?"reference":"floating":h],d=eu(await s.getClippingRect({element:(n=await(s.isElement==null?void 0:s.isElement(m)))==null||n?m:m.contextElement||await(s.getDocumentElement==null?void 0:s.getDocumentElement(a.floating)),boundary:c,rootBoundary:f,strategy:l})),x=h==="floating"?{x:i,y:r,width:o.floating.width,height:o.floating.height}:o.reference,_=await(s.getOffsetParent==null?void 0:s.getOffsetParent(a.floating)),S=await(s.isElement==null?void 0:s.isElement(_))&&await(s.getScale==null?void 0:s.getScale(_))||{x:1,y:1},A=eu(s.convertOffsetParentRelativeRectToViewportRelativeRect?await s.convertOffsetParentRelativeRectToViewportRelativeRect({elements:a,rect:x,offsetParent:_,strategy:l}):x);return{top:(d.top-A.top+v.top)/S.y,bottom:(A.bottom-d.bottom+v.bottom)/S.y,left:(d.left-A.left+v.left)/S.x,right:(A.right-d.right+v.right)/S.x}}const NA=50,DA=async(t,e,n)=>{const{placement:i="bottom",strategy:r="absolute",middleware:s=[],platform:o}=n,a=o.detectOverflow?o:{...o,detectOverflow:LA},l=await(o.isRTL==null?void 0:o.isRTL(e));let c=await o.getElementRects({reference:t,floating:e,strategy:r}),{x:f,y:h}=Vg(c,i,l),u=i,p=0;const v={};for(let g=0;g<s.length;g++){const m=s[g];if(!m)continue;const{name:d,fn:x}=m,{x:_,y:S,data:A,reset:E}=await x({x:f,y:h,initialPlacement:i,placement:u,strategy:r,middlewareData:v,rects:c,platform:a,elements:{reference:t,floating:e}});f=_??f,h=S??h,v[d]={...v[d],...A},E&&p<NA&&(p++,typeof E=="object"&&(E.placement&&(u=E.placement),E.rects&&(c=E.rects===!0?await o.getElementRects({reference:t,floating:e,strategy:r}):E.rects),{x:f,y:h}=Vg(c,u,l)),g=-1)}return{x:f,y:h,placement:u,strategy:r,middlewareData:v}},IA=t=>({name:"arrow",options:t,async fn(e){const{x:n,y:i,placement:r,rects:s,platform:o,elements:a,middlewareData:l}=e,{element:c,padding:f=0}=zi(t,e)||{};if(c==null)return{};const h=Cy(f),u={x:n,y:i},p=Bp(r),v=zp(p),g=await o.getDimensions(c),m=p==="y",d=m?"top":"left",x=m?"bottom":"right",_=m?"clientHeight":"clientWidth",S=s.reference[v]+s.reference[p]-u[p]-s.floating[v],A=u[p]-s.reference[p],E=await(o.getOffsetParent==null?void 0:o.getOffsetParent(c));let y=E?E[_]:0;(!y||!await(o.isElement==null?void 0:o.isElement(E)))&&(y=a.floating[_]||s.floating[v]);const D=S/2-A/2,M=y/2-g[v]/2-1,T=Ar(h[d],M),H=Ar(h[x],M),F=y-g[v]-H,Q=y/2-g[v]/2+D,L=by(T,Q,F),k=!l.arrow&&Bo(r)!=null&&Q!==L&&s.reference[v]/2-(Q<T?T:H)-g[v]/2<0,V=k?Q<T?Q-T:Q-F:0;return{[p]:u[p]+V,data:{[p]:L,centerOffset:Q-L-V,...k&&{alignmentOffset:V}},reset:k}}}),UA=function(t){return t===void 0&&(t={}),{name:"flip",options:t,async fn(e){var n,i;const{placement:r,middlewareData:s,rects:o,initialPlacement:a,platform:l,elements:c}=e,{mainAxis:f=!0,crossAxis:h=!0,fallbackPlacements:u,fallbackStrategy:p="bestFit",fallbackAxisSideDirection:v="none",flipAlignment:g=!0,...m}=zi(t,e);if((n=s.arrow)!=null&&n.alignmentOffset)return{};const d=br(r),x=li(a),_=br(a)===a,S=await(l.isRTL==null?void 0:l.isRTL(c.floating)),A=u||(_||!g?[Jc(a)]:TA(a)),E=v!=="none";!u&&E&&A.push(...RA(a,g,v,S));const y=[a,...A],D=await l.detectOverflow(e,m),M=[];let T=((i=s.flip)==null?void 0:i.overflows)||[];if(f&&M.push(D[d]),h){const L=wA(r,o,S);M.push(D[L[0]],D[L[1]])}if(T=[...T,{placement:r,overflows:M}],!M.every(L=>L<=0)){var H,F;const L=(((H=s.flip)==null?void 0:H.index)||0)+1,k=y[L];if(k&&(!(h==="alignment"?x!==li(k):!1)||T.every(N=>li(N.placement)===x?N.overflows[0]>0:!0)))return{data:{index:L,overflows:T},reset:{placement:k}};let V=(F=T.filter(Z=>Z.overflows[0]<=0).sort((Z,N)=>Z.overflows[1]-N.overflows[1])[0])==null?void 0:F.placement;if(!V)switch(p){case"bestFit":{var Q;const Z=(Q=T.filter(N=>{if(E){const z=li(N.placement);return z===x||z==="y"}return!0}).map(N=>[N.placement,N.overflows.filter(z=>z>0).reduce((z,W)=>z+W,0)]).sort((N,z)=>N[1]-z[1])[0])==null?void 0:Q[0];Z&&(V=Z);break}case"initialPlacement":V=a;break}if(r!==V)return{reset:{placement:V}}}return{}}}};function Wg(t,e){return{top:t.top-e.height,right:t.right-e.width,bottom:t.bottom-e.height,left:t.left-e.width}}function jg(t){return EA.some(e=>t[e]>=0)}const OA=function(t){return t===void 0&&(t={}),{name:"hide",options:t,async fn(e){const{rects:n,platform:i}=e,{strategy:r="referenceHidden",...s}=zi(t,e);switch(r){case"referenceHidden":{const o=await i.detectOverflow(e,{...s,elementContext:"reference"}),a=Wg(o,n.reference);return{data:{referenceHiddenOffsets:a,referenceHidden:jg(a)}}}case"escaped":{const o=await i.detectOverflow(e,{...s,altBoundary:!0}),a=Wg(o,n.floating);return{data:{escapedOffsets:a,escaped:jg(a)}}}default:return{}}}}},Ry=new Set(["left","top"]);async function FA(t,e){const{placement:n,platform:i,elements:r}=t,s=await(i.isRTL==null?void 0:i.isRTL(r.floating)),o=br(n),a=Bo(n),l=li(n)==="y",c=Ry.has(o)?-1:1,f=s&&l?-1:1,h=zi(e,t);let{mainAxis:u,crossAxis:p,alignmentAxis:v}=typeof h=="number"?{mainAxis:h,crossAxis:0,alignmentAxis:null}:{mainAxis:h.mainAxis||0,crossAxis:h.crossAxis||0,alignmentAxis:h.alignmentAxis};return a&&typeof v=="number"&&(p=a==="end"?v*-1:v),l?{x:p*f,y:u*c}:{x:u*c,y:p*f}}const kA=function(t){return t===void 0&&(t=0),{name:"offset",options:t,async fn(e){var n,i;const{x:r,y:s,placement:o,middlewareData:a}=e,l=await FA(e,t);return o===((n=a.offset)==null?void 0:n.placement)&&(i=a.arrow)!=null&&i.alignmentOffset?{}:{x:r+l.x,y:s+l.y,data:{...l,placement:o}}}}},zA=function(t){return t===void 0&&(t={}),{name:"shift",options:t,async fn(e){const{x:n,y:i,placement:r,platform:s}=e,{mainAxis:o=!0,crossAxis:a=!1,limiter:l={fn:x=>{let{x:_,y:S}=x;return{x:_,y:S}}},...c}=zi(t,e),f={x:n,y:i},h=await s.detectOverflow(e,c),u=li(r),p=kp(u);let v=f[p],g=f[u];const m=(x,_)=>by(_+h[x==="y"?"top":"left"],_,_-h[x==="y"?"bottom":"right"]);o&&(v=m(p,v)),a&&(g=m(u,g));const d=l.fn({...e,[p]:v,[u]:g});return{...d,data:{x:d.x-n,y:d.y-i,enabled:{[p]:o,[u]:a}}}}}},BA=function(t){return t===void 0&&(t={}),{options:t,fn(e){var n,i;const{x:r,y:s,placement:o,rects:a,middlewareData:l}=e,{offset:c=0,mainAxis:f=!0,crossAxis:h=!0}=zi(t,e),u={x:r,y:s},p=li(o),v=kp(p);let g=u[v],m=u[p];const d=zi(c,e),x=typeof d=="number"?{mainAxis:d,crossAxis:0}:{mainAxis:(n=d.mainAxis)!=null?n:0,crossAxis:(i=d.crossAxis)!=null?i:0};if(f){const A=v==="y"?"height":"width",E=a.reference[v]-a.floating[A]+x.mainAxis,y=a.reference[v]+a.reference[A]-x.mainAxis;g<E?g=E:g>y&&(g=y)}if(h){var _,S;const A=v==="y"?"width":"height",E=Ry.has(br(o)),y=a.reference[p]-a.floating[A]+(E&&((_=l.offset)==null?void 0:_[p])||0)+(E?0:x.crossAxis),D=a.reference[p]+a.reference[A]+(E?0:((S=l.offset)==null?void 0:S[p])||0)-(E?x.crossAxis:0);m<y?m=y:m>D&&(m=D)}return{[v]:g,[p]:m}}}},HA=function(t){return t===void 0&&(t={}),{name:"size",options:t,async fn(e){const{placement:n,rects:i,platform:r,elements:s}=e,{apply:o=()=>{},...a}=zi(t,e),l=await r.detectOverflow(e,a),c=br(n),f=Bo(n),h=li(n)==="y",{width:u,height:p}=i.floating;let v,g;c==="top"||c==="bottom"?(v=c,g=f===(await(r.isRTL==null?void 0:r.isRTL(s.floating))?"start":"end")?"left":"right"):(g=c,v=f==="end"?"top":"bottom");const m=p-l.top-l.bottom,d=u-l.left-l.right,x=Ar(p-l[v],m),_=Ar(u-l[g],d),S=e.middlewareData.shift,A=!S;let E=x,y=_;S!=null&&S.enabled.x&&(y=d),S!=null&&S.enabled.y&&(E=m),A&&!f&&(h?y=u-2*Di(l.left,l.right):E=p-2*Di(l.top,l.bottom)),await o({...e,availableWidth:y,availableHeight:E});const D=await r.getDimensions(s.floating);return u!==D.width||p!==D.height?{reset:{rects:!0}}:{}}}};function Pu(){return typeof window<"u"}function Ho(t){return Py(t)?(t.nodeName||"").toLowerCase():"#document"}function dn(t){var e;return(t==null||(e=t.ownerDocument)==null?void 0:e.defaultView)||window}function Vi(t){var e;return(e=(Py(t)?t.ownerDocument:t.document)||window.document)==null?void 0:e.documentElement}function Py(t){return Pu()?t instanceof Node||t instanceof dn(t).Node:!1}function di(t){return Pu()?t instanceof Element||t instanceof dn(t).Element:!1}function Ir(t){return Pu()?t instanceof HTMLElement||t instanceof dn(t).HTMLElement:!1}function Xg(t){return!Pu()||typeof ShadowRoot>"u"?!1:t instanceof ShadowRoot||t instanceof dn(t).ShadowRoot}function Lu(t){const{overflow:e,overflowX:n,overflowY:i,display:r}=hi(t);return/auto|scroll|overlay|hidden|clip/.test(e+i+n)&&r!=="inline"&&r!=="contents"}function GA(t){return/^(table|td|th)$/.test(Ho(t))}function Nu(t){try{if(t.matches(":popover-open"))return!0}catch{}try{return t.matches(":modal")}catch{return!1}}const VA=/transform|translate|scale|rotate|perspective|filter/,WA=/paint|layout|strict|content/,Br=t=>!!t&&t!=="none";let Pf;function Hp(t){const e=di(t)?hi(t):t;return Br(e.transform)||Br(e.translate)||Br(e.scale)||Br(e.rotate)||Br(e.perspective)||!Gp()&&(Br(e.backdropFilter)||Br(e.filter))||VA.test(e.willChange||"")||WA.test(e.contain||"")}function jA(t){let e=ms(t);for(;Ir(e)&&!ja(e);){if(Hp(e))return e;if(Nu(e))return null;e=ms(e)}return null}function Gp(){return Pf==null&&(Pf=typeof CSS<"u"&&CSS.supports&&CSS.supports("-webkit-backdrop-filter","none")),Pf}function ja(t){return/^(html|body|#document)$/.test(Ho(t))}function hi(t){return dn(t).getComputedStyle(t)}function Du(t){return di(t)?{scrollLeft:t.scrollLeft,scrollTop:t.scrollTop}:{scrollLeft:t.scrollX,scrollTop:t.scrollY}}function ms(t){if(Ho(t)==="html")return t;const e=t.assignedSlot||t.parentNode||Xg(t)&&t.host||Vi(t);return Xg(e)?e.host:e}function Ly(t){const e=ms(t);return ja(e)?(t.ownerDocument||t).body:Ir(e)&&Lu(e)?e:Ly(e)}function Xa(t,e,n){var i;e===void 0&&(e=[]),n===void 0&&(n=!0);const r=Ly(t),s=r===((i=t.ownerDocument)==null?void 0:i.body),o=dn(r);if(s){const a=Eh(o);return e.concat(o,o.visualViewport||[],Lu(r)?r:[],a&&n?Xa(a):[])}else return e.concat(r,Xa(r,[],n))}function Eh(t){return t.parent&&Object.getPrototypeOf(t.parent)?t.frameElement:null}function Ny(t){const e=hi(t);let n=parseFloat(e.width)||0,i=parseFloat(e.height)||0;const r=Ir(t),s=r?t.offsetWidth:n,o=r?t.offsetHeight:i,a=Qc(n)!==s||Qc(i)!==o;return a&&(n=s,i=o),{width:n,height:i,$:a}}function Vp(t){return di(t)?t:t.contextElement}function vo(t){const e=Vp(t);if(!Ir(e))return Ii(1);const n=e.getBoundingClientRect(),{width:i,height:r,$:s}=Ny(e);let o=(s?Qc(n.width):n.width)/i,a=(s?Qc(n.height):n.height)/r;return(!o||!Number.isFinite(o))&&(o=1),(!a||!Number.isFinite(a))&&(a=1),{x:o,y:a}}const XA=Ii(0);function Dy(t){const e=dn(t);return!Gp()||!e.visualViewport?XA:{x:e.visualViewport.offsetLeft,y:e.visualViewport.offsetTop}}function $A(t,e,n){return e===void 0&&(e=!1),!!n&&e&&n===dn(t)}function gs(t,e,n,i){e===void 0&&(e=!1),n===void 0&&(n=!1);const r=t.getBoundingClientRect(),s=Vp(t);let o=Ii(1);e&&(i?di(i)&&(o=vo(i)):o=vo(t));const a=$A(s,n,i)?Dy(s):Ii(0);let l=(r.left+a.x)/o.x,c=(r.top+a.y)/o.y,f=r.width/o.x,h=r.height/o.y;if(s&&i){const u=dn(s),p=di(i)?dn(i):i;let v=u,g=Eh(v);for(;g&&p!==v;){const m=vo(g),d=g.getBoundingClientRect(),x=hi(g),_=d.left+(g.clientLeft+parseFloat(x.paddingLeft))*m.x,S=d.top+(g.clientTop+parseFloat(x.paddingTop))*m.y;l*=m.x,c*=m.y,f*=m.x,h*=m.y,l+=_,c+=S,v=dn(g),g=Eh(v)}}return eu({width:f,height:h,x:l,y:c})}function Iu(t,e){const n=Du(t).scrollLeft;return e?e.left+n:gs(Vi(t)).left+n}function Iy(t,e){const n=t.getBoundingClientRect(),i=n.left+e.scrollLeft-Iu(t,n),r=n.top+e.scrollTop;return{x:i,y:r}}function YA(t){let{elements:e,rect:n,offsetParent:i,strategy:r}=t;const s=r==="fixed",o=Vi(i),a=e?Nu(e.floating):!1;if(i===o||a&&s)return n;let l={scrollLeft:0,scrollTop:0},c=Ii(1);const f=Ii(0),h=Ir(i);if((h||!s)&&((Ho(i)!=="body"||Lu(o))&&(l=Du(i)),h)){const p=gs(i);c=vo(i),f.x=p.x+i.clientLeft,f.y=p.y+i.clientTop}const u=o&&!h&&!s?Iy(o,l):Ii(0);return{width:n.width*c.x,height:n.height*c.y,x:n.x*c.x-l.scrollLeft*c.x+f.x+u.x,y:n.y*c.y-l.scrollTop*c.y+f.y+u.y}}function qA(t){return t.getClientRects?Array.from(t.getClientRects()):[]}function KA(t){const e=Du(t),n=t.ownerDocument.body,i=Di(t.scrollWidth,t.clientWidth,n.scrollWidth,n.clientWidth),r=Di(t.scrollHeight,t.clientHeight,n.scrollHeight,n.clientHeight);let s=-e.scrollLeft+Iu(t);const o=-e.scrollTop;return hi(n).direction==="rtl"&&(s+=Di(t.clientWidth,n.clientWidth)-i),{width:i,height:r,x:s,y:o}}const ZA=25;function QA(t,e,n){n===void 0&&(n="viewport");const i=n==="layoutViewport",r=dn(t),s=Vi(t),o=r.visualViewport;let a=s.clientWidth,l=s.clientHeight,c=0,f=0;if(o){const u=!Gp()||e==="fixed";i?u||(c=-o.offsetLeft,f=-o.offsetTop):(a=o.width,l=o.height,u&&(c=o.offsetLeft,f=o.offsetTop))}if(Iu(s)<=0){const u=s.ownerDocument,p=u.body,v=getComputedStyle(p),g=u.compatMode==="CSS1Compat"&&parseFloat(v.marginLeft)+parseFloat(v.marginRight)||0,m=Math.abs(s.clientWidth-p.clientWidth-g),d=getComputedStyle(s).scrollbarGutter==="stable both-edges"?m/2:m;d<=ZA&&(a-=d)}return{width:a,height:l,x:c,y:f}}function JA(t,e){const n=gs(t,!0,e==="fixed"),i=n.top+t.clientTop,r=n.left+t.clientLeft,s=vo(t),o=t.clientWidth*s.x,a=t.clientHeight*s.y,l=r*s.x,c=i*s.y;return{width:o,height:a,x:l,y:c}}function $g(t,e,n){let i;if(e==="viewport"||e==="layoutViewport")i=QA(t,n,e);else if(e==="document")i=KA(Vi(t));else if(di(e))i=JA(e,n);else{const r=Dy(t);i={x:e.x-r.x,y:e.y-r.y,width:e.width,height:e.height}}return eu(i)}function e1(t,e){const n=e.get(t);if(n)return n;let i=Xa(t,[],!1).filter(a=>di(a)&&Ho(a)!=="body"),r=null;const s=hi(t).position==="fixed";let o=s?ms(t):t;for(;di(o)&&!ja(o);){const a=hi(o),l=Hp(o),c=r?r.position:s?"fixed":"";!l&&(c==="fixed"||c==="absolute"&&a.position==="static")?i=i.filter(h=>h!==o):r=a,o=ms(o)}return e.set(t,i),i}function t1(t){let{element:e,boundary:n,rootBoundary:i,strategy:r}=t;const o=[...n==="clippingAncestors"?Nu(e)?[]:e1(e,this._c):[].concat(n),i],a=$g(e,o[0],r);let l=a.top,c=a.right,f=a.bottom,h=a.left;for(let u=1;u<o.length;u++){const p=$g(e,o[u],r);l=Di(p.top,l),c=Ar(p.right,c),f=Ar(p.bottom,f),h=Di(p.left,h)}return{width:c-h,height:f-l,x:h,y:l}}function n1(t){const{width:e,height:n}=Ny(t);return{width:e,height:n}}function i1(t,e,n){const i=Ir(e),r=Vi(e),s=n==="fixed",o=gs(t,!0,s,e);let a={scrollLeft:0,scrollTop:0};const l=Ii(0);if((i||!s)&&((Ho(e)!=="body"||Lu(r))&&(a=Du(e)),i)){const u=gs(e,!0,s,e);l.x=u.x+e.clientLeft,l.y=u.y+e.clientTop}!i&&r&&(l.x=Iu(r));const c=r&&!i&&!s?Iy(r,a):Ii(0),f=o.left+a.scrollLeft-l.x-c.x,h=o.top+a.scrollTop-l.y-c.y;return{x:f,y:h,width:o.width,height:o.height}}function Lf(t){return hi(t).position==="static"}function Yg(t,e){if(!Ir(t)||hi(t).position==="fixed")return null;if(e)return e(t);let n=t.offsetParent;return Vi(t)===n&&(n=n.ownerDocument.body),n}function Uy(t,e){const n=dn(t);if(Nu(t))return n;if(!Ir(t)){let r=ms(t);for(;r&&!ja(r);){if(di(r)&&!Lf(r))return r;r=ms(r)}return n}let i=Yg(t,e);for(;i&&GA(i)&&Lf(i);)i=Yg(i,e);return i&&ja(i)&&Lf(i)&&!Hp(i)?n:i||jA(t)||n}const r1=async function(t){const e=this.getOffsetParent||Uy,n=this.getDimensions,i=await n(t.floating);return{reference:i1(t.reference,await e(t.floating),t.strategy),floating:{x:0,y:0,width:i.width,height:i.height}}};function s1(t){return hi(t).direction==="rtl"}const o1={convertOffsetParentRelativeRectToViewportRelativeRect:YA,getDocumentElement:Vi,getClippingRect:t1,getOffsetParent:Uy,getElementRects:r1,getClientRects:qA,getDimensions:n1,getScale:vo,isElement:di,isRTL:s1};function Oy(t,e){return t.x===e.x&&t.y===e.y&&t.width===e.width&&t.height===e.height}function a1(t,e,n){let i=null,r;const s=Vi(t);function o(){var f;clearTimeout(r),(f=i)==null||f.disconnect(),i=null}function a(f,h){f===void 0&&(f=!1),h===void 0&&(h=1),o();const u=t.getBoundingClientRect(),{left:p,top:v,width:g,height:m}=u;if(f||e(),!g||!m)return;const d=Pl(v),x=Pl(s.clientWidth-(p+g)),_=Pl(s.clientHeight-(v+m)),S=Pl(p),E={rootMargin:-d+"px "+-x+"px "+-_+"px "+-S+"px",threshold:Di(0,Ar(1,h))||1};let y=!0;function D(M){const T=M[0].intersectionRatio;if(!Oy(u,t.getBoundingClientRect()))return a();if(T!==h){if(!y)return a();T?a(!1,T):r=setTimeout(()=>{a(!1,1e-7)},1e3)}y=!1}try{i=new IntersectionObserver(D,{...E,root:s.ownerDocument})}catch{i=new IntersectionObserver(D,E)}i.observe(t)}const l=dn(t),c=()=>a(n);return l.addEventListener("resize",c),a(!0),()=>{l.removeEventListener("resize",c),o()}}function l1(t,e,n,i){i===void 0&&(i={});const{ancestorScroll:r=!0,ancestorResize:s=!0,elementResize:o=typeof ResizeObserver=="function",layoutShift:a=typeof IntersectionObserver=="function",animationFrame:l=!1}=i,c=Vp(t),f=r||s?[...c?Xa(c):[],...e?Xa(e):[]]:[];f.forEach(d=>{r&&d.addEventListener("scroll",n),s&&d.addEventListener("resize",n)});const h=c&&a?a1(c,n,s):null;let u=-1,p=null;o&&(p=new ResizeObserver(d=>{let[x]=d;x&&x.target===c&&p&&e&&(p.unobserve(e),cancelAnimationFrame(u),u=requestAnimationFrame(()=>{var _;(_=p)==null||_.observe(e)})),n()}),c&&!l&&p.observe(c),e&&p.observe(e));let v,g=l?gs(t):null;l&&m();function m(){const d=gs(t);g&&!Oy(g,d)&&n(),g=d,v=requestAnimationFrame(m)}return n(),()=>{var d;f.forEach(x=>{r&&x.removeEventListener("scroll",n),s&&x.removeEventListener("resize",n)}),h?.(),(d=p)==null||d.disconnect(),p=null,l&&cancelAnimationFrame(v)}}const c1=kA,u1=zA,f1=UA,d1=HA,h1=OA,qg=IA,p1=BA,m1=(t,e,n)=>{const i=new Map,r=n??{},s={...o1,...r.platform,_c:i};return DA(t,e,{...r,platform:s})};var g1=typeof document<"u",v1=function(){},yc=g1?I.useLayoutEffect:v1;function tu(t,e){if(t===e)return!0;if(typeof t!=typeof e)return!1;if(typeof t=="function"&&t.toString()===e.toString())return!0;let n,i,r;if(t&&e&&typeof t=="object"){if(Array.isArray(t)){if(n=t.length,n!==e.length)return!1;for(i=n;i--!==0;)if(!tu(t[i],e[i]))return!1;return!0}if(r=Object.keys(t),n=r.length,n!==Object.keys(e).length)return!1;for(i=n;i--!==0;)if(!{}.hasOwnProperty.call(e,r[i]))return!1;for(i=n;i--!==0;){const s=r[i];if(!(s==="_owner"&&t.$$typeof)&&!tu(t[s],e[s]))return!1}return!0}return t!==t&&e!==e}function Fy(t){return typeof window>"u"?1:(t.ownerDocument.defaultView||window).devicePixelRatio||1}function Kg(t,e){const n=Fy(t);return Math.round(e*n)/n}function Nf(t){const e=I.useRef(t);return yc(()=>{e.current=t}),e}function _1(t){t===void 0&&(t={});const{placement:e="bottom",strategy:n="absolute",middleware:i=[],platform:r,elements:{reference:s,floating:o}={},transform:a=!0,whileElementsMounted:l,open:c}=t,[f,h]=I.useState({x:0,y:0,strategy:n,placement:e,middlewareData:{},isPositioned:!1}),[u,p]=I.useState(i);tu(u,i)||p(i);const[v,g]=I.useState(null),[m,d]=I.useState(null),x=I.useCallback(N=>{N!==E.current&&(E.current=N,g(N))},[]),_=I.useCallback(N=>{N!==y.current&&(y.current=N,d(N))},[]),S=s||v,A=o||m,E=I.useRef(null),y=I.useRef(null),D=I.useRef(f),M=l!=null,T=Nf(l),H=Nf(r),F=Nf(c),Q=I.useCallback(()=>{if(!E.current||!y.current)return;const N={placement:e,strategy:n,middleware:u};H.current&&(N.platform=H.current),m1(E.current,y.current,N).then(z=>{const W={...z,isPositioned:F.current!==!1};L.current&&!tu(D.current,W)&&(D.current=W,Cu.flushSync(()=>{h(W)}))})},[u,e,n,H,F]);yc(()=>{c===!1&&D.current.isPositioned&&(D.current.isPositioned=!1,h(N=>({...N,isPositioned:!1})))},[c]);const L=I.useRef(!1);yc(()=>(L.current=!0,()=>{L.current=!1}),[]),yc(()=>{if(S&&(E.current=S),A&&(y.current=A),S&&A){if(T.current)return T.current(S,A,Q);Q()}},[S,A,Q,T,M]);const k=I.useMemo(()=>({reference:E,floating:y,setReference:x,setFloating:_}),[x,_]),V=I.useMemo(()=>({reference:S,floating:A}),[S,A]),Z=I.useMemo(()=>{const N={position:n,left:0,top:0};if(!V.floating)return N;const z=Kg(V.floating,f.x),W=Kg(V.floating,f.y);return a?{...N,transform:"translate("+z+"px, "+W+"px)",...Fy(V.floating)>=1.5&&{willChange:"transform"}}:{position:n,left:z,top:W}},[n,a,V.floating,f.x,f.y]);return I.useMemo(()=>({...f,update:Q,refs:k,elements:V,floatingStyles:Z}),[f,Q,k,V,Z])}const x1=t=>{function e(n){return{}.hasOwnProperty.call(n,"current")}return{name:"arrow",options:t,fn(n){const{element:i,padding:r}=typeof t=="function"?t(n):t;return i&&e(i)?i.current!=null?qg({element:i.current,padding:r}).fn(n):{}:i?qg({element:i,padding:r}).fn(n):{}}}},y1=(t,e)=>{const n=c1(t);return{name:n.name,fn:n.fn,options:[t,e]}},S1=(t,e)=>{const n=u1(t);return{name:n.name,fn:n.fn,options:[t,e]}},E1=(t,e)=>({fn:p1(t).fn,options:[t,e]}),M1=(t,e)=>{const n=f1(t);return{name:n.name,fn:n.fn,options:[t,e]}},w1=(t,e)=>{const n=d1(t);return{name:n.name,fn:n.fn,options:[t,e]}},T1=(t,e)=>{const n=h1(t);return{name:n.name,fn:n.fn,options:[t,e]}},A1=(t,e)=>{const n=x1(t);return{name:n.name,fn:n.fn,options:[t,e]}};var b1="Arrow",ky=I.forwardRef((t,e)=>{const{children:n,width:i=10,height:r=5,...s}=t;return C.jsx(Gi.svg,{...s,ref:e,width:i,height:r,viewBox:"0 0 30 10",preserveAspectRatio:"none",children:t.asChild?n:C.jsx("polygon",{points:"0,0 30,0 15,10"})})});ky.displayName=b1;var C1=ky;function R1(t,e=[]){let n=[];function i(s,o){const a=I.createContext(o),l=n.length;n=[...n,o];function c(h){const{scope:u,children:p,...v}=h,g=u?.[t][l]||a,m=I.useMemo(()=>v,Object.values(v));return C.jsx(g.Provider,{value:m,children:p})}function f(h,u){const p=u?.[t][l]||a,v=I.useContext(p);if(v)return v;if(o!==void 0)return o;throw new Error(`\`${h}\` must be used within \`${s}\``)}return c.displayName=s+"Provider",[c,f]}const r=()=>{const s=n.map(o=>I.createContext(o));return function(a){const l=a?.[t]||s;return I.useMemo(()=>({[`__scope${t}`]:{...a,[t]:l}}),[a,l])}};return r.scopeName=t,[i,P1(r,...e)]}function P1(...t){const e=t[0];if(t.length===1)return e;const n=()=>{const i=t.map(r=>({useScope:r(),scopeName:r.scopeName}));return function(s){const o=i.reduce((a,{useScope:l,scopeName:c})=>{const h=l(s)[`__scope${c}`];return{...a,...h}},{});return I.useMemo(()=>({[`__scope${e.scopeName}`]:o}),[o])}};return n.scopeName=e.scopeName,n}function L1(t){const[e,n]=I.useState(void 0);return ps(()=>{if(t){n({width:t.offsetWidth,height:t.offsetHeight});const i=new ResizeObserver(r=>{if(!Array.isArray(r)||!r.length)return;const s=r[0];let o,a;if("borderBoxSize"in s){const l=s.borderBoxSize,c=Array.isArray(l)?l[0]:l;o=c.inlineSize,a=c.blockSize}else o=t.offsetWidth,a=t.offsetHeight;n({width:o,height:a})});return i.observe(t,{box:"border-box"}),()=>i.unobserve(t)}else n(void 0)},[t]),e}var Wp="Popper",[zy,By]=R1(Wp),[N1,Hy]=zy(Wp),Gy=t=>{const{__scopePopper:e,children:n}=t,[i,r]=I.useState(null);return C.jsx(N1,{scope:e,anchor:i,onAnchorChange:r,children:n})};Gy.displayName=Wp;var Vy="PopperAnchor",Wy=I.forwardRef((t,e)=>{const{__scopePopper:n,virtualRef:i,...r}=t,s=Hy(Vy,n),o=I.useRef(null),a=Dr(e,o);return I.useEffect(()=>{s.onAnchorChange(i?.current||o.current)}),i?null:C.jsx(Gi.div,{...r,ref:a})});Wy.displayName=Vy;var jp="PopperContent",[D1,I1]=zy(jp),jy=I.forwardRef((t,e)=>{const{__scopePopper:n,side:i="bottom",sideOffset:r=0,align:s="center",alignOffset:o=0,arrowPadding:a=0,avoidCollisions:l=!0,collisionBoundary:c=[],collisionPadding:f=0,sticky:h="partial",hideWhenDetached:u=!1,updatePositionStrategy:p="optimized",onPlaced:v,...g}=t,m=Hy(jp,n),[d,x]=I.useState(null),_=Dr(e,te=>x(te)),[S,A]=I.useState(null),E=L1(S),y=E?.width??0,D=E?.height??0,M=i+(s!=="center"?"-"+s:""),T=typeof f=="number"?f:{top:0,right:0,bottom:0,left:0,...f},H=Array.isArray(c)?c:[c],F=H.length>0,Q={padding:T,boundary:H.filter(O1),altBoundary:F},{refs:L,floatingStyles:k,placement:V,isPositioned:Z,middlewareData:N}=_1({strategy:"fixed",placement:M,whileElementsMounted:(...te)=>l1(...te,{animationFrame:p==="always"}),elements:{reference:m.anchor},middleware:[y1({mainAxis:r+D,alignmentAxis:o}),l&&S1({mainAxis:!0,crossAxis:!1,limiter:h==="partial"?E1():void 0,...Q}),l&&M1({...Q}),w1({...Q,apply:({elements:te,rects:pe,availableWidth:xe,availableHeight:_e})=>{const{width:Ie,height:j}=pe.reference,Oe=te.floating.style;Oe.setProperty("--radix-popper-available-width",`${xe}px`),Oe.setProperty("--radix-popper-available-height",`${_e}px`),Oe.setProperty("--radix-popper-anchor-width",`${Ie}px`),Oe.setProperty("--radix-popper-anchor-height",`${j}px`)}}),S&&A1({element:S,padding:a}),F1({arrowWidth:y,arrowHeight:D}),u&&T1({strategy:"referenceHidden",...Q})]}),[z,W]=Yy(V),ee=Tr(v);ps(()=>{Z&&ee?.()},[Z,ee]);const ne=N.arrow?.x,O=N.arrow?.y,X=N.arrow?.centerOffset!==0,[J,ie]=I.useState();return ps(()=>{d&&ie(window.getComputedStyle(d).zIndex)},[d]),C.jsx("div",{ref:L.setFloating,"data-radix-popper-content-wrapper":"",style:{...k,transform:Z?k.transform:"translate(0, -200%)",minWidth:"max-content",zIndex:J,"--radix-popper-transform-origin":[N.transformOrigin?.x,N.transformOrigin?.y].join(" "),...N.hide?.referenceHidden&&{visibility:"hidden",pointerEvents:"none"}},dir:t.dir,children:C.jsx(D1,{scope:n,placedSide:z,onArrowChange:A,arrowX:ne,arrowY:O,shouldHideArrow:X,children:C.jsx(Gi.div,{"data-side":z,"data-align":W,...g,ref:_,style:{...g.style,animation:Z?void 0:"none"}})})})});jy.displayName=jp;var Xy="PopperArrow",U1={top:"bottom",right:"left",bottom:"top",left:"right"},$y=I.forwardRef(function(e,n){const{__scopePopper:i,...r}=e,s=I1(Xy,i),o=U1[s.placedSide];return C.jsx("span",{ref:s.onArrowChange,style:{position:"absolute",left:s.arrowX,top:s.arrowY,[o]:0,transformOrigin:{top:"",right:"0 0",bottom:"center 0",left:"100% 0"}[s.placedSide],transform:{top:"translateY(100%)",right:"translateY(50%) rotate(90deg) translateX(-50%)",bottom:"rotate(180deg)",left:"translateY(50%) rotate(-90deg) translateX(50%)"}[s.placedSide],visibility:s.shouldHideArrow?"hidden":void 0},children:C.jsx(C1,{...r,ref:n,style:{...r.style,display:"block"}})})});$y.displayName=Xy;function O1(t){return t!==null}var F1=t=>({name:"transformOrigin",options:t,fn(e){const{placement:n,rects:i,middlewareData:r}=e,o=r.arrow?.centerOffset!==0,a=o?0:t.arrowWidth,l=o?0:t.arrowHeight,[c,f]=Yy(n),h={start:"0%",center:"50%",end:"100%"}[f],u=(r.arrow?.x??0)+a/2,p=(r.arrow?.y??0)+l/2;let v="",g="";return c==="bottom"?(v=o?h:`${u}px`,g=`${-l}px`):c==="top"?(v=o?h:`${u}px`,g=`${i.floating.height+l}px`):c==="right"?(v=`${-l}px`,g=o?h:`${p}px`):c==="left"&&(v=`${i.floating.width+l}px`,g=o?h:`${p}px`),{data:{x:v,y:g}}}});function Yy(t){const[e,n="center"]=t.split("-");return[e,n]}var k1=Gy,qy=Wy,z1=jy,B1=$y,H1="Portal",Ky=I.forwardRef((t,e)=>{const{container:n,...i}=t,[r,s]=I.useState(!1);ps(()=>s(!0),[]);const o=n||r&&globalThis?.document?.body;return o?sT.createPortal(C.jsx(Gi.div,{...i,ref:e}),o):null});Ky.displayName=H1;function G1(t,e){return I.useReducer((n,i)=>e[n][i]??n,t)}var Xp=t=>{const{present:e,children:n}=t,i=V1(e),r=typeof n=="function"?n({present:i.isPresent}):I.Children.only(n),s=Dr(i.ref,W1(r));return typeof n=="function"||i.isPresent?I.cloneElement(r,{ref:s}):null};Xp.displayName="Presence";function V1(t){const[e,n]=I.useState(),i=I.useRef({}),r=I.useRef(t),s=I.useRef("none"),o=t?"mounted":"unmounted",[a,l]=G1(o,{mounted:{UNMOUNT:"unmounted",ANIMATION_OUT:"unmountSuspended"},unmountSuspended:{MOUNT:"mounted",ANIMATION_END:"unmounted"},unmounted:{MOUNT:"mounted"}});return I.useEffect(()=>{const c=Ll(i.current);s.current=a==="mounted"?c:"none"},[a]),ps(()=>{const c=i.current,f=r.current;if(f!==t){const u=s.current,p=Ll(c);t?l("MOUNT"):p==="none"||c?.display==="none"?l("UNMOUNT"):l(f&&u!==p?"ANIMATION_OUT":"UNMOUNT"),r.current=t}},[t,l]),ps(()=>{if(e){let c;const f=e.ownerDocument.defaultView??window,h=p=>{const g=Ll(i.current).includes(p.animationName);if(p.target===e&&g&&(l("ANIMATION_END"),!r.current)){const m=e.style.animationFillMode;e.style.animationFillMode="forwards",c=f.setTimeout(()=>{e.style.animationFillMode==="forwards"&&(e.style.animationFillMode=m)})}},u=p=>{p.target===e&&(s.current=Ll(i.current))};return e.addEventListener("animationstart",u),e.addEventListener("animationcancel",h),e.addEventListener("animationend",h),()=>{f.clearTimeout(c),e.removeEventListener("animationstart",u),e.removeEventListener("animationcancel",h),e.removeEventListener("animationend",h)}}else l("ANIMATION_END")},[e,l]),{isPresent:["mounted","unmountSuspended"].includes(a),ref:I.useCallback(c=>{c&&(i.current=getComputedStyle(c)),n(c)},[])}}function Ll(t){return t?.animationName||"none"}function W1(t){let e=Object.getOwnPropertyDescriptor(t.props,"ref")?.get,n=e&&"isReactWarning"in e&&e.isReactWarning;return n?t.ref:(e=Object.getOwnPropertyDescriptor(t,"ref")?.get,n=e&&"isReactWarning"in e&&e.isReactWarning,n?t.props.ref:t.props.ref||t.ref)}function j1({prop:t,defaultProp:e,onChange:n=()=>{}}){const[i,r]=X1({defaultProp:e,onChange:n}),s=t!==void 0,o=s?t:i,a=Tr(n),l=I.useCallback(c=>{if(s){const h=typeof c=="function"?c(t):c;h!==t&&a(h)}else r(c)},[s,t,r,a]);return[o,l]}function X1({defaultProp:t,onChange:e}){const n=I.useState(t),[i]=n,r=I.useRef(i),s=Tr(e);return I.useEffect(()=>{r.current!==i&&(s(i),r.current=i)},[i,r,s]),n}var $1=function(t){if(typeof document>"u")return null;var e=Array.isArray(t)?t[0]:t;return e.ownerDocument.body},ws=new WeakMap,Nl=new WeakMap,Dl={},Df=0,Zy=function(t){return t&&(t.host||Zy(t.parentNode))},Y1=function(t,e){return e.map(function(n){if(t.contains(n))return n;var i=Zy(n);return i&&t.contains(i)?i:(console.error("aria-hidden",n,"in not contained inside",t,". Doing nothing"),null)}).filter(function(n){return!!n})},q1=function(t,e,n,i){var r=Y1(e,Array.isArray(t)?t:[t]);Dl[n]||(Dl[n]=new WeakMap);var s=Dl[n],o=[],a=new Set,l=new Set(r),c=function(h){!h||a.has(h)||(a.add(h),c(h.parentNode))};r.forEach(c);var f=function(h){!h||l.has(h)||Array.prototype.forEach.call(h.children,function(u){if(a.has(u))f(u);else try{var p=u.getAttribute(i),v=p!==null&&p!=="false",g=(ws.get(u)||0)+1,m=(s.get(u)||0)+1;ws.set(u,g),s.set(u,m),o.push(u),g===1&&v&&Nl.set(u,!0),m===1&&u.setAttribute(n,"true"),v||u.setAttribute(i,"true")}catch(d){console.error("aria-hidden: cannot operate on ",u,d)}})};return f(e),a.clear(),Df++,function(){o.forEach(function(h){var u=ws.get(h)-1,p=s.get(h)-1;ws.set(h,u),s.set(h,p),u||(Nl.has(h)||h.removeAttribute(i),Nl.delete(h)),p||h.removeAttribute(n)}),Df--,Df||(ws=new WeakMap,ws=new WeakMap,Nl=new WeakMap,Dl={})}},K1=function(t,e,n){n===void 0&&(n="data-aria-hidden");var i=Array.from(Array.isArray(t)?t:[t]),r=$1(t);return r?(i.push.apply(i,Array.from(r.querySelectorAll("[aria-live], script"))),q1(i,r,n,"aria-hidden")):function(){return null}},ai=function(){return ai=Object.assign||function(e){for(var n,i=1,r=arguments.length;i<r;i++){n=arguments[i];for(var s in n)Object.prototype.hasOwnProperty.call(n,s)&&(e[s]=n[s])}return e},ai.apply(this,arguments)};function Qy(t,e){var n={};for(var i in t)Object.prototype.hasOwnProperty.call(t,i)&&e.indexOf(i)<0&&(n[i]=t[i]);if(t!=null&&typeof Object.getOwnPropertySymbols=="function")for(var r=0,i=Object.getOwnPropertySymbols(t);r<i.length;r++)e.indexOf(i[r])<0&&Object.prototype.propertyIsEnumerable.call(t,i[r])&&(n[i[r]]=t[i[r]]);return n}function Z1(t,e,n){if(n||arguments.length===2)for(var i=0,r=e.length,s;i<r;i++)(s||!(i in e))&&(s||(s=Array.prototype.slice.call(e,0,i)),s[i]=e[i]);return t.concat(s||Array.prototype.slice.call(e))}var Sc="right-scroll-bar-position",Ec="width-before-scroll-bar",Q1="with-scroll-bars-hidden",J1="--removed-body-scroll-bar-size";function If(t,e){return typeof t=="function"?t(e):t&&(t.current=e),t}function eb(t,e){var n=I.useState(function(){return{value:t,callback:e,facade:{get current(){return n.value},set current(i){var r=n.value;r!==i&&(n.value=i,n.callback(i,r))}}}})[0];return n.callback=e,n.facade}var tb=typeof window<"u"?I.useLayoutEffect:I.useEffect,Zg=new WeakMap;function nb(t,e){var n=eb(null,function(i){return t.forEach(function(r){return If(r,i)})});return tb(function(){var i=Zg.get(n);if(i){var r=new Set(i),s=new Set(t),o=n.current;r.forEach(function(a){s.has(a)||If(a,null)}),s.forEach(function(a){r.has(a)||If(a,o)})}Zg.set(n,t)},[t]),n}function ib(t){return t}function rb(t,e){e===void 0&&(e=ib);var n=[],i=!1,r={read:function(){if(i)throw new Error("Sidecar: could not `read` from an `assigned` medium. `read` could be used only with `useMedium`.");return n.length?n[n.length-1]:t},useMedium:function(s){var o=e(s,i);return n.push(o),function(){n=n.filter(function(a){return a!==o})}},assignSyncMedium:function(s){for(i=!0;n.length;){var o=n;n=[],o.forEach(s)}n={push:function(a){return s(a)},filter:function(){return n}}},assignMedium:function(s){i=!0;var o=[];if(n.length){var a=n;n=[],a.forEach(s),o=n}var l=function(){var f=o;o=[],f.forEach(s)},c=function(){return Promise.resolve().then(l)};c(),n={push:function(f){o.push(f),c()},filter:function(f){return o=o.filter(f),n}}}};return r}function sb(t){t===void 0&&(t={});var e=rb(null);return e.options=ai({async:!0,ssr:!1},t),e}var Jy=function(t){var e=t.sideCar,n=Qy(t,["sideCar"]);if(!e)throw new Error("Sidecar: please provide `sideCar` property to import the right car");var i=e.read();if(!i)throw new Error("Sidecar medium not found");return I.createElement(i,ai({},n))};Jy.isSideCarExport=!0;function ob(t,e){return t.useMedium(e),Jy}var eS=sb(),Uf=function(){},Uu=I.forwardRef(function(t,e){var n=I.useRef(null),i=I.useState({onScrollCapture:Uf,onWheelCapture:Uf,onTouchMoveCapture:Uf}),r=i[0],s=i[1],o=t.forwardProps,a=t.children,l=t.className,c=t.removeScrollBar,f=t.enabled,h=t.shards,u=t.sideCar,p=t.noIsolation,v=t.inert,g=t.allowPinchZoom,m=t.as,d=m===void 0?"div":m,x=t.gapMode,_=Qy(t,["forwardProps","children","className","removeScrollBar","enabled","shards","sideCar","noIsolation","inert","allowPinchZoom","as","gapMode"]),S=u,A=nb([n,e]),E=ai(ai({},_),r);return I.createElement(I.Fragment,null,f&&I.createElement(S,{sideCar:eS,removeScrollBar:c,shards:h,noIsolation:p,inert:v,setCallbacks:s,allowPinchZoom:!!g,lockRef:n,gapMode:x}),o?I.cloneElement(I.Children.only(a),ai(ai({},E),{ref:A})):I.createElement(d,ai({},E,{className:l,ref:A}),a))});Uu.defaultProps={enabled:!0,removeScrollBar:!0,inert:!1};Uu.classNames={fullWidth:Ec,zeroRight:Sc};var ab=function(){if(typeof __webpack_nonce__<"u")return __webpack_nonce__};function lb(){if(!document)return null;var t=document.createElement("style");t.type="text/css";var e=ab();return e&&t.setAttribute("nonce",e),t}function cb(t,e){t.styleSheet?t.styleSheet.cssText=e:t.appendChild(document.createTextNode(e))}function ub(t){var e=document.head||document.getElementsByTagName("head")[0];e.appendChild(t)}var fb=function(){var t=0,e=null;return{add:function(n){t==0&&(e=lb())&&(cb(e,n),ub(e)),t++},remove:function(){t--,!t&&e&&(e.parentNode&&e.parentNode.removeChild(e),e=null)}}},db=function(){var t=fb();return function(e,n){I.useEffect(function(){return t.add(e),function(){t.remove()}},[e&&n])}},tS=function(){var t=db(),e=function(n){var i=n.styles,r=n.dynamic;return t(i,r),null};return e},hb={left:0,top:0,right:0,gap:0},Of=function(t){return parseInt(t||"",10)||0},pb=function(t){var e=window.getComputedStyle(document.body),n=e[t==="padding"?"paddingLeft":"marginLeft"],i=e[t==="padding"?"paddingTop":"marginTop"],r=e[t==="padding"?"paddingRight":"marginRight"];return[Of(n),Of(i),Of(r)]},mb=function(t){if(t===void 0&&(t="margin"),typeof window>"u")return hb;var e=pb(t),n=document.documentElement.clientWidth,i=window.innerWidth;return{left:e[0],top:e[1],right:e[2],gap:Math.max(0,i-n+e[2]-e[0])}},gb=tS(),_o="data-scroll-locked",vb=function(t,e,n,i){var r=t.left,s=t.top,o=t.right,a=t.gap;return n===void 0&&(n="margin"),`
  .`.concat(Q1,` {
   overflow: hidden `).concat(i,`;
   padding-right: `).concat(a,"px ").concat(i,`;
  }
  body[`).concat(_o,`] {
    overflow: hidden `).concat(i,`;
    overscroll-behavior: contain;
    `).concat([e&&"position: relative ".concat(i,";"),n==="margin"&&`
    padding-left: `.concat(r,`px;
    padding-top: `).concat(s,`px;
    padding-right: `).concat(o,`px;
    margin-left:0;
    margin-top:0;
    margin-right: `).concat(a,"px ").concat(i,`;
    `),n==="padding"&&"padding-right: ".concat(a,"px ").concat(i,";")].filter(Boolean).join(""),`
  }
  
  .`).concat(Sc,` {
    right: `).concat(a,"px ").concat(i,`;
  }
  
  .`).concat(Ec,` {
    margin-right: `).concat(a,"px ").concat(i,`;
  }
  
  .`).concat(Sc," .").concat(Sc,` {
    right: 0 `).concat(i,`;
  }
  
  .`).concat(Ec," .").concat(Ec,` {
    margin-right: 0 `).concat(i,`;
  }
  
  body[`).concat(_o,`] {
    `).concat(J1,": ").concat(a,`px;
  }
`)},Qg=function(){var t=parseInt(document.body.getAttribute(_o)||"0",10);return isFinite(t)?t:0},_b=function(){I.useEffect(function(){return document.body.setAttribute(_o,(Qg()+1).toString()),function(){var t=Qg()-1;t<=0?document.body.removeAttribute(_o):document.body.setAttribute(_o,t.toString())}},[])},xb=function(t){var e=t.noRelative,n=t.noImportant,i=t.gapMode,r=i===void 0?"margin":i;_b();var s=I.useMemo(function(){return mb(r)},[r]);return I.createElement(gb,{styles:vb(s,!e,r,n?"":"!important")})},Mh=!1;if(typeof window<"u")try{var Il=Object.defineProperty({},"passive",{get:function(){return Mh=!0,!0}});window.addEventListener("test",Il,Il),window.removeEventListener("test",Il,Il)}catch{Mh=!1}var Ts=Mh?{passive:!1}:!1,yb=function(t){return t.tagName==="TEXTAREA"},nS=function(t,e){if(!(t instanceof Element))return!1;var n=window.getComputedStyle(t);return n[e]!=="hidden"&&!(n.overflowY===n.overflowX&&!yb(t)&&n[e]==="visible")},Sb=function(t){return nS(t,"overflowY")},Eb=function(t){return nS(t,"overflowX")},Jg=function(t,e){var n=e.ownerDocument,i=e;do{typeof ShadowRoot<"u"&&i instanceof ShadowRoot&&(i=i.host);var r=iS(t,i);if(r){var s=rS(t,i),o=s[1],a=s[2];if(o>a)return!0}i=i.parentNode}while(i&&i!==n.body);return!1},Mb=function(t){var e=t.scrollTop,n=t.scrollHeight,i=t.clientHeight;return[e,n,i]},wb=function(t){var e=t.scrollLeft,n=t.scrollWidth,i=t.clientWidth;return[e,n,i]},iS=function(t,e){return t==="v"?Sb(e):Eb(e)},rS=function(t,e){return t==="v"?Mb(e):wb(e)},Tb=function(t,e){return t==="h"&&e==="rtl"?-1:1},Ab=function(t,e,n,i,r){var s=Tb(t,window.getComputedStyle(e).direction),o=s*i,a=n.target,l=e.contains(a),c=!1,f=o>0,h=0,u=0;do{var p=rS(t,a),v=p[0],g=p[1],m=p[2],d=g-m-s*v;(v||d)&&iS(t,a)&&(h+=d,u+=v),a instanceof ShadowRoot?a=a.host:a=a.parentNode}while(!l&&a!==document.body||l&&(e.contains(a)||e===a));return(f&&Math.abs(h)<1||!f&&Math.abs(u)<1)&&(c=!0),c},Ul=function(t){return"changedTouches"in t?[t.changedTouches[0].clientX,t.changedTouches[0].clientY]:[0,0]},ev=function(t){return[t.deltaX,t.deltaY]},tv=function(t){return t&&"current"in t?t.current:t},bb=function(t,e){return t[0]===e[0]&&t[1]===e[1]},Cb=function(t){return`
  .block-interactivity-`.concat(t,` {pointer-events: none;}
  .allow-interactivity-`).concat(t,` {pointer-events: all;}
`)},Rb=0,As=[];function Pb(t){var e=I.useRef([]),n=I.useRef([0,0]),i=I.useRef(),r=I.useState(Rb++)[0],s=I.useState(tS)[0],o=I.useRef(t);I.useEffect(function(){o.current=t},[t]),I.useEffect(function(){if(t.inert){document.body.classList.add("block-interactivity-".concat(r));var g=Z1([t.lockRef.current],(t.shards||[]).map(tv),!0).filter(Boolean);return g.forEach(function(m){return m.classList.add("allow-interactivity-".concat(r))}),function(){document.body.classList.remove("block-interactivity-".concat(r)),g.forEach(function(m){return m.classList.remove("allow-interactivity-".concat(r))})}}},[t.inert,t.lockRef.current,t.shards]);var a=I.useCallback(function(g,m){if("touches"in g&&g.touches.length===2||g.type==="wheel"&&g.ctrlKey)return!o.current.allowPinchZoom;var d=Ul(g),x=n.current,_="deltaX"in g?g.deltaX:x[0]-d[0],S="deltaY"in g?g.deltaY:x[1]-d[1],A,E=g.target,y=Math.abs(_)>Math.abs(S)?"h":"v";if("touches"in g&&y==="h"&&E.type==="range")return!1;var D=Jg(y,E);if(!D)return!0;if(D?A=y:(A=y==="v"?"h":"v",D=Jg(y,E)),!D)return!1;if(!i.current&&"changedTouches"in g&&(_||S)&&(i.current=A),!A)return!0;var M=i.current||A;return Ab(M,m,g,M==="h"?_:S)},[]),l=I.useCallback(function(g){var m=g;if(!(!As.length||As[As.length-1]!==s)){var d="deltaY"in m?ev(m):Ul(m),x=e.current.filter(function(A){return A.name===m.type&&(A.target===m.target||m.target===A.shadowParent)&&bb(A.delta,d)})[0];if(x&&x.should){m.cancelable&&m.preventDefault();return}if(!x){var _=(o.current.shards||[]).map(tv).filter(Boolean).filter(function(A){return A.contains(m.target)}),S=_.length>0?a(m,_[0]):!o.current.noIsolation;S&&m.cancelable&&m.preventDefault()}}},[]),c=I.useCallback(function(g,m,d,x){var _={name:g,delta:m,target:d,should:x,shadowParent:Lb(d)};e.current.push(_),setTimeout(function(){e.current=e.current.filter(function(S){return S!==_})},1)},[]),f=I.useCallback(function(g){n.current=Ul(g),i.current=void 0},[]),h=I.useCallback(function(g){c(g.type,ev(g),g.target,a(g,t.lockRef.current))},[]),u=I.useCallback(function(g){c(g.type,Ul(g),g.target,a(g,t.lockRef.current))},[]);I.useEffect(function(){return As.push(s),t.setCallbacks({onScrollCapture:h,onWheelCapture:h,onTouchMoveCapture:u}),document.addEventListener("wheel",l,Ts),document.addEventListener("touchmove",l,Ts),document.addEventListener("touchstart",f,Ts),function(){As=As.filter(function(g){return g!==s}),document.removeEventListener("wheel",l,Ts),document.removeEventListener("touchmove",l,Ts),document.removeEventListener("touchstart",f,Ts)}},[]);var p=t.removeScrollBar,v=t.inert;return I.createElement(I.Fragment,null,v?I.createElement(s,{styles:Cb(r)}):null,p?I.createElement(xb,{gapMode:t.gapMode}):null)}function Lb(t){for(var e=null;t!==null;)t instanceof ShadowRoot&&(e=t.host,t=t.host),t=t.parentNode;return e}const Nb=ob(eS,Pb);var sS=I.forwardRef(function(t,e){return I.createElement(Uu,ai({},t,{ref:e,sideCar:Nb}))});sS.classNames=Uu.classNames;var $p="Popover",[oS]=qT($p,[By]),rl=By(),[Db,Ur]=oS($p),aS=t=>{const{__scopePopover:e,children:n,open:i,defaultOpen:r,onOpenChange:s,modal:o=!1}=t,a=rl(e),l=I.useRef(null),[c,f]=I.useState(!1),[h=!1,u]=j1({prop:i,defaultProp:r,onChange:s});return C.jsx(k1,{...a,children:C.jsx(Db,{scope:e,contentId:SA(),triggerRef:l,open:h,onOpenChange:u,onOpenToggle:I.useCallback(()=>u(p=>!p),[u]),hasCustomAnchor:c,onCustomAnchorAdd:I.useCallback(()=>f(!0),[]),onCustomAnchorRemove:I.useCallback(()=>f(!1),[]),modal:o,children:n})})};aS.displayName=$p;var lS="PopoverAnchor",Ib=I.forwardRef((t,e)=>{const{__scopePopover:n,...i}=t,r=Ur(lS,n),s=rl(n),{onCustomAnchorAdd:o,onCustomAnchorRemove:a}=r;return I.useEffect(()=>(o(),()=>a()),[o,a]),C.jsx(qy,{...s,...i,ref:e})});Ib.displayName=lS;var cS="PopoverTrigger",uS=I.forwardRef((t,e)=>{const{__scopePopover:n,...i}=t,r=Ur(cS,n),s=rl(n),o=Dr(e,r.triggerRef),a=C.jsx(Gi.button,{type:"button","aria-haspopup":"dialog","aria-expanded":r.open,"aria-controls":r.contentId,"data-state":mS(r.open),...i,ref:o,onClick:xr(t.onClick,r.onOpenToggle)});return r.hasCustomAnchor?a:C.jsx(qy,{asChild:!0,...s,children:a})});uS.displayName=cS;var Yp="PopoverPortal",[Ub,Ob]=oS(Yp,{forceMount:void 0}),fS=t=>{const{__scopePopover:e,forceMount:n,children:i,container:r}=t,s=Ur(Yp,e);return C.jsx(Ub,{scope:e,forceMount:n,children:C.jsx(Xp,{present:n||s.open,children:C.jsx(Ky,{asChild:!0,container:r,children:i})})})};fS.displayName=Yp;var Lo="PopoverContent",dS=I.forwardRef((t,e)=>{const n=Ob(Lo,t.__scopePopover),{forceMount:i=n.forceMount,...r}=t,s=Ur(Lo,t.__scopePopover);return C.jsx(Xp,{present:i||s.open,children:s.modal?C.jsx(Fb,{...r,ref:e}):C.jsx(kb,{...r,ref:e})})});dS.displayName=Lo;var Fb=I.forwardRef((t,e)=>{const n=Ur(Lo,t.__scopePopover),i=I.useRef(null),r=Dr(e,i),s=I.useRef(!1);return I.useEffect(()=>{const o=i.current;if(o)return K1(o)},[]),C.jsx(sS,{as:Fp,allowPinchZoom:!0,children:C.jsx(hS,{...t,ref:r,trapFocus:n.open,disableOutsidePointerEvents:!0,onCloseAutoFocus:xr(t.onCloseAutoFocus,o=>{o.preventDefault(),s.current||n.triggerRef.current?.focus()}),onPointerDownOutside:xr(t.onPointerDownOutside,o=>{const a=o.detail.originalEvent,l=a.button===0&&a.ctrlKey===!0,c=a.button===2||l;s.current=c},{checkForDefaultPrevented:!1}),onFocusOutside:xr(t.onFocusOutside,o=>o.preventDefault(),{checkForDefaultPrevented:!1})})})}),kb=I.forwardRef((t,e)=>{const n=Ur(Lo,t.__scopePopover),i=I.useRef(!1),r=I.useRef(!1);return C.jsx(hS,{...t,ref:e,trapFocus:!1,disableOutsidePointerEvents:!1,onCloseAutoFocus:s=>{t.onCloseAutoFocus?.(s),s.defaultPrevented||(i.current||n.triggerRef.current?.focus(),s.preventDefault()),i.current=!1,r.current=!1},onInteractOutside:s=>{t.onInteractOutside?.(s),s.defaultPrevented||(i.current=!0,s.detail.originalEvent.type==="pointerdown"&&(r.current=!0));const o=s.target;n.triggerRef.current?.contains(o)&&s.preventDefault(),s.detail.originalEvent.type==="focusin"&&r.current&&s.preventDefault()}})}),hS=I.forwardRef((t,e)=>{const{__scopePopover:n,trapFocus:i,onOpenAutoFocus:r,onCloseAutoFocus:s,disableOutsidePointerEvents:o,onEscapeKeyDown:a,onPointerDownOutside:l,onFocusOutside:c,onInteractOutside:f,...h}=t,u=Ur(Lo,n),p=rl(n);return fA(),C.jsx(Ty,{asChild:!0,loop:!0,trapped:i,onMountAutoFocus:r,onUnmountAutoFocus:s,children:C.jsx(My,{asChild:!0,disableOutsidePointerEvents:o,onInteractOutside:f,onEscapeKeyDown:a,onPointerDownOutside:l,onFocusOutside:c,onDismiss:()=>u.onOpenChange(!1),children:C.jsx(z1,{"data-state":mS(u.open),role:"dialog",id:u.contentId,...p,...h,ref:e,style:{...h.style,"--radix-popover-content-transform-origin":"var(--radix-popper-transform-origin)","--radix-popover-content-available-width":"var(--radix-popper-available-width)","--radix-popover-content-available-height":"var(--radix-popper-available-height)","--radix-popover-trigger-width":"var(--radix-popper-anchor-width)","--radix-popover-trigger-height":"var(--radix-popper-anchor-height)"}})})})}),pS="PopoverClose",zb=I.forwardRef((t,e)=>{const{__scopePopover:n,...i}=t,r=Ur(pS,n);return C.jsx(Gi.button,{type:"button",...i,ref:e,onClick:xr(t.onClick,()=>r.onOpenChange(!1))})});zb.displayName=pS;var Bb="PopoverArrow",Hb=I.forwardRef((t,e)=>{const{__scopePopover:n,...i}=t,r=rl(n);return C.jsx(B1,{...r,...i,ref:e})});Hb.displayName=Bb;function mS(t){return t?"open":"closed"}var gS=aS,vS=uS,_S=fS,xS=dS;function Gb(t,e){if(Object.is(t,e))return!0;if(typeof t!="object"||t===null||typeof e!="object"||e===null)return!1;if(t instanceof Map&&e instanceof Map){if(t.size!==e.size)return!1;for(const[i,r]of t)if(!Object.is(r,e.get(i)))return!1;return!0}if(t instanceof Set&&e instanceof Set){if(t.size!==e.size)return!1;for(const i of t)if(!e.has(i))return!1;return!0}const n=Object.keys(t);if(n.length!==Object.keys(e).length)return!1;for(const i of n)if(!Object.prototype.hasOwnProperty.call(e,i)||!Object.is(t[i],e[i]))return!1;return!0}const{useRef:Vb}=Bh;function yS(t){const e=Vb();return n=>{const i=t(n);return Gb(e.current,i)?e.current:e.current=i}}const nu={ok:0,warn:1,bad:2};function qp(t){const e=[],n=t.health,i=n.procs||{},r=t.gate,s=t.lost;e.push(["Link",s?"bad":(t.rtt??0)>150?"warn":"ok",s?"lost":t.rtt==null?"…":t.rtt+" ms"]),e.push(["Motion gate",!r||r[0]==="start"?"ok":r[0]==="pause"?"warn":"bad",r?r[0]+" · "+r[1]:"open"]);const o=n.robot||{},a=o.health,l=o.power;if(e.push(["Robot data",o.feed==="running"?"ok":o.feed==="down"?"bad":"warn",o.feed==="running"?`feed running${o.cpu!=null?" · "+o.cpu+"% cpu":""}`:o.feed==="down"?"down · "+(o.why||"?"):o.feed==="starting"?"starting":o.feed==="restart"?"restarting (shedding odometry)":o.feed?"off":"…"]),o.feed==="running"){const u=a?Object.entries(a.estop||{}).filter(([,p])=>p).map(([p])=>p.replace("_"," ")+" e-stop"):[];e.push(["Robot",a?u.length||a.errors.length?"bad":"ok":"warn",a?u.length?u.join(", "):a.errors.length?a.errors[0]+(a.errors.length>1?` (+${a.errors.length-1})`:""):"no errors":"no report"]),l&&l.soc!=null?e.push(["Battery",l.soc<20?"bad":l.soc<35||(l.faults||[]).length?"warn":"ok",`${l.soc.toFixed(0)}% · ${l.charging?"charging":l.plug===1?"charger plugged in":"on battery"} · ${l.v} V`]):l&&l.err&&e.push(["Battery","warn","no reading · "+l.err])}e.push(["Voice loop",i.voice?"ok":"bad",i.voice?"running":"not running"]);const c=Te.frontAt&&nl()-Te.frontAt<45,f=Te.front;e.push(["Voice board",i.voice?f&&f.link==="up"&&c?"ok":f?"bad":"warn":"warn",f?f.link==="up"&&c?`link up · ${f.cpu??"–"}% cpu`:"link down":"no report yet"]);const h=n.llm||{};if(e.push(["LLM",h.ok?h.ms>500?"warn":"ok":"bad",h.none?"not used (echo brain)":h.ok?`${h.model||"local"} · ${h.ms} ms`:"not responding"]),e.push(["TTS",i.tts?"ok":"warn",i.tts?"sidecar running":"sidecar down (fallback voice)"]),n.gpu&&e.push(["Thor GPU",n.gpu.pct>90?"warn":"ok",`${n.gpu.pct}% · ${n.gpu.temp}°C`]),n.cpu!=null&&e.push(["Thor CPU 11–13",n.cpu>85?"warn":"ok",`${n.cpu.toFixed(0)}%`]),n.console_cpu!=null){const u=n.console_cpu+(o.cpu||0);e.push(["Console cost",u>25?"warn":"ok",`${u.toFixed(1)}% of a core · console ${n.console_cpu}%${o.cpu!=null?" · feed "+o.cpu+"%":""}`])}return e}function SS(t){return t.reduce((e,n)=>nu[n[1]]>nu[e[1]]?n:e,t[0])}function Wb(t,e){const n=SS(e),i=e.filter(r=>r[1]!=="ok").length;return t.gate===void 0&&t.lost?"Connecting":i===0?`All OK · ${t.rtt??"–"}ms`:i===1?`${n[0]}: ${n[2]}`:`${i} issues · ${n[0]}`}const nv=.03,jb=t=>t.replace(/^idx\d+_/,"").replace(/_joint/," j").replace(/_/g," ");function Xb(t){const e=ht.armsNow();if(!e||!t)return null;const n=Object.entries(t).filter(([i])=>i in e).map(([i,r])=>[i,Math.abs(e[i]-r)]).sort((i,r)=>r[1]-i[1]);return n.length?n[0]:null}function $b(t){const e=t.health,n=t.gate,i=qp(t).filter(c=>!["Console cost","Thor CPU 11–13","Motion gate"].includes(c[0])&&(t.session.live||!["Voice loop","Voice board"].includes(c[0]))),r=t.setup.settings||{},s=r.start_pose,o=(t.setup.poses||{})[s];if(i.splice(1,0,["Motion gate",n?n[0]==="stop"?"warn":"ok":"warn",n?n[0]==="start"?"START: ready":n[0]+" · "+n[1]:"open (a task is running)"]),i.push(["Start pose",o?"ok":"bad",o?`'${s}' · saved ${o.saved||"?"}`:`'${s}' not saved`]),o){const c=Xb(o.joints);i.push(["Arms at start pose",c==null?"warn":c[1]<nv?"ok":"warn",c==null?"no joint reading":c[1]<nv?`yes · worst ${(c[1]*1e3).toFixed(0)} mrad`:`no · ${jb(c[0])} ${(c[1]*1e3).toFixed(0)} mrad off`])}const a=(t.setup.brains||[]).find(c=>c.id===r.brain),l=(e.llms||{})[r.brain];return a&&i.push(["Brain",a.id==="echo"?"warn":l&&l.ok?"ok":a.id==="local"?"warn":"bad",`${a.name} · `+(a.id==="echo"?"no LLM: repeats what it hears":l&&l.ok?`${(e.running||{})[a.id]||l.model||"up"} · ${l.ms} ms`:a.id==="local"?"down · Go live starts it":"not running")]),e.disk&&i.push(["Disk",e.disk.free_gb<1?"bad":e.disk.free_gb<5?"warn":"ok",`${e.disk.free_gb} GB free · ${e.disk.pct}% used`]),e.gpu&&i.push(["GPU temperature",e.gpu.temp>85?"warn":"ok",`${e.gpu.temp}°C`]),i.filter(c=>c[0]!=="LLM"&&c[0]!=="Thor GPU")}const iv={Link:"Check the ssh tunnel (scripts/console.sh).","Motion gate":"STOPPED: RESET drives the arms to the start pose; then START.","Robot data":"The console restarts the feed by itself; see $ROPLAY_DATA/feed/feed.err.",Robot:"Release the e-stop / clear the error on the robot before START.",Battery:"Charge before a long session.","Start pose":"Put the arms where they should start and save the pose.","Arms at start pose":"RESET drives them there; START refuses until they are.",Brain:"Start its server, or pick another brain.",TTS:"Go live starts it; until then the fallback voice speaks.",Disk:"Free space in $ROPLAY_DATA (sessions/, turns/, logs/).","GPU temperature":"Let it cool; check the fan.","Voice loop":"Go live starts it.","Voice board":"Check the voice board link."};function Or(t){const[,e]=I.useReducer(n=>n+1,0);I.useEffect(()=>{const n=setInterval(e,t);return()=>clearInterval(n)},[t])}function Kp(t,e){I.useEffect(()=>ht.want(t),e)}function Zp({id:t,title:e,tools:n,children:i,notice:r,className:s,headClass:o}){return C.jsxs("section",{className:"pane "+(s||""),id:t,children:[C.jsxs("div",{className:"ph "+(o||""),children:[C.jsx("h2",{children:e}),n&&C.jsx("div",{className:"tools",children:n})]}),C.jsxs("div",{className:"pbody",children:[i,r&&C.jsxs("div",{className:"ov "+(r.kind||""),role:"status",children:[C.jsx("b",{children:r.title}),r.text&&C.jsx("p",{children:r.text}),r.m&&C.jsx("div",{className:"m",children:r.m})]})]})]})}function iu({value:t,options:e,onChange:n,title:i}){return C.jsx("div",{className:"seg",title:i,children:e.map(([r,s,o])=>C.jsx("button",{className:r===t?"on":"",title:o,onClick:()=>n(r),children:s},r))})}function Yb({slot:t}){nt(yS(i=>[i.gate,i.lost,i.session,i.gateSince]));const e=nt(i=>i.holding[t]),n=Op(t);return C.jsxs("button",{className:`big hit slot${t}${yy[n]?" hold":""}${e?" holding":""}`,disabled:n==="off",title:$T(n),"data-mode":n,onPointerDown:i=>{i.button||(i.currentTarget.setPointerCapture?.(i.pointerId),Ta(t))},onPointerUp:()=>Ni(t),onPointerCancel:()=>Ni(t),onContextMenu:i=>i.preventDefault(),onKeyDown:i=>{i.key==="Enter"&&i.preventDefault()},children:[C.jsx("span",{className:"fill"}),C.jsx("span",{className:"t",children:n==="off"?WT[t]:jT[n]})," ",C.jsx("kbd",{children:VT[t]})]})}function qb(){const t=nt(n=>n.gate),e=nt(n=>n.lost);I.useEffect(()=>{const n=t?t[0]:null,i=document.body.classList;i.toggle("linklost",e),i.toggle("paused",!e&&n==="pause"),i.toggle("stopped",!e&&n==="stop")},[t,e])}function Kb(){nt(yS(i=>[i.gate,i.lost,i.session,i.active])),Or(1e3);const{shape:t,text:e,title:n}=XT();return C.jsxs("span",{className:"pill state",title:n,children:[C.jsx("span",{className:"shape",children:t}),C.jsx("span",{className:"tx",children:e})]})}function Zb(){const t=nt();Or(1e3);const e=qp(t),n=SS(e),[i,r]=I.useState(!1);return I.useEffect(()=>{const s=o=>{o.key.toLowerCase()==="h"&&!o.target.closest?.("input,textarea,select")&&r(a=>!a)};return addEventListener("keydown",s),()=>removeEventListener("keydown",s)},[]),C.jsxs(gS,{open:i,onOpenChange:r,children:[C.jsx(vS,{asChild:!0,children:C.jsxs("button",{className:`pill health hit ${n[1]==="ok"?"":n[1]}`,title:"Status (H)",children:[C.jsx("span",{className:`dot ${n[1]}`}),C.jsx("span",{className:"tx",children:Wb(t,e)})," ▾"]})}),C.jsx(_S,{children:C.jsxs(xS,{className:"pop",align:"end",sideOffset:8,children:[e.map(([s,o,a])=>C.jsxs("div",{className:"row",children:[C.jsx("i",{className:`dot ${o}`}),C.jsx("span",{children:s}),C.jsx("b",{children:a})]},s)),C.jsx("button",{className:"go",onClick:()=>{r(!1),is("System")},children:"Open System"})]})})]})}function Qb(){const t=nt(s=>s.session),n=nt(s=>s.personas).find(s=>s.id===t.persona),i=n?n.name.replace(/^The /,""):t.persona||"",r=t.live&&t.ready===!1;return t.busy?C.jsxs("span",{className:"sess",children:[C.jsx("i",{className:"dot warn"}),t.busy,"…"]}):r?C.jsxs("span",{className:"sess",children:[C.jsx("i",{className:"dot warn"}),i," · starting…"]}):t.live?C.jsxs("span",{className:"sess",title:`Session live: ${t.persona} · ${t.role}`,children:[C.jsx("i",{className:"dot ok"}),i]}):C.jsx("span",{className:"sess",style:{color:"var(--faint)"},children:"no session"})}function Jb({panesMenu:t,onKeys:e}){qb();const n=nt(r=>r.screen),i=(r,s,o)=>C.jsxs("button",{className:n===r?"on":"",title:s,onClick:()=>is(r),children:[r,o]});return C.jsxs("header",{className:"top",children:[Up.map(r=>C.jsx(Yb,{slot:r},r)),C.jsx("span",{className:"sep"}),C.jsx(Kb,{}),C.jsx("span",{className:"spacer"}),C.jsx(Zb,{}),C.jsx("span",{style:{visibility:n==="Operate"?"visible":"hidden",display:"flex"},children:t}),C.jsxs("nav",{className:"nav",children:[i("Setup","S"),i("Operate","O",C.jsx(Qb,{})),i("System","Y")]}),C.jsx("a",{className:"classic",href:"/#"+n.toLowerCase(),title:"The classic console: persona, pose, LLM and audio editors, Navigation",children:"Classic"}),C.jsx("button",{className:"ghost hit",onClick:e,title:"Keyboard shortcuts (?)",children:"?"})]})}const{createElement:No,createContext:eC,forwardRef:ES,useCallback:nn,useContext:MS,useEffect:rs,useImperativeHandle:wS,useLayoutEffect:tC,useMemo:nC,useRef:sn,useState:xo}=Hh,rv=Hh[`useId${Math.random()}`.slice(0,5)],iC=tC,Ou=eC(null);Ou.displayName="PanelGroupContext";const ss=iC,rC=typeof rv=="function"?rv:()=>null;let sC=0;function Qp(t=null){const e=rC(),n=sn(t||e||null);return n.current===null&&(n.current=""+sC++),t??n.current}function TS({children:t,className:e="",collapsedSize:n,collapsible:i,defaultSize:r,forwardedRef:s,id:o,maxSize:a,minSize:l,onCollapse:c,onExpand:f,onResize:h,order:u,style:p,tagName:v="div",...g}){const m=MS(Ou);if(m===null)throw Error("Panel components must be rendered within a PanelGroup container");const{collapsePanel:d,expandPanel:x,getPanelSize:_,getPanelStyle:S,groupId:A,isPanelCollapsed:E,reevaluatePanelConstraints:y,registerPanel:D,resizePanel:M,unregisterPanel:T}=m,H=Qp(o),F=sn({callbacks:{onCollapse:c,onExpand:f,onResize:h},constraints:{collapsedSize:n,collapsible:i,defaultSize:r,maxSize:a,minSize:l},id:H,idIsFromProps:o!==void 0,order:u});sn({didLogMissingDefaultSizeWarning:!1}),ss(()=>{const{callbacks:L,constraints:k}=F.current,V={...k};F.current.id=H,F.current.idIsFromProps=o!==void 0,F.current.order=u,L.onCollapse=c,L.onExpand=f,L.onResize=h,k.collapsedSize=n,k.collapsible=i,k.defaultSize=r,k.maxSize=a,k.minSize=l,(V.collapsedSize!==k.collapsedSize||V.collapsible!==k.collapsible||V.maxSize!==k.maxSize||V.minSize!==k.minSize)&&y(F.current,V)}),ss(()=>{const L=F.current;return D(L),()=>{T(L)}},[u,H,D,T]),wS(s,()=>({collapse:()=>{d(F.current)},expand:L=>{x(F.current,L)},getId(){return H},getSize(){return _(F.current)},isCollapsed(){return E(F.current)},isExpanded(){return!E(F.current)},resize:L=>{M(F.current,L)}}),[d,x,_,E,H,M]);const Q=S(F.current,r);return No(v,{...g,children:t,className:e,id:o,style:{...Q,...p},"data-panel":"","data-panel-collapsible":i||void 0,"data-panel-group-id":A,"data-panel-id":H,"data-panel-size":parseFloat(""+Q.flexGrow).toFixed(1)})}const AS=ES((t,e)=>No(TS,{...t,forwardedRef:e}));TS.displayName="Panel";AS.displayName="forwardRef(Panel)";let oC;function aC(){return oC}let wh=null,rr=null;function lC(t,e){if(e){const n=(e&LS)!==0,i=(e&NS)!==0,r=(e&DS)!==0,s=(e&IS)!==0;if(n)return r?"se-resize":s?"ne-resize":"e-resize";if(i)return r?"sw-resize":s?"nw-resize":"w-resize";if(r)return"s-resize";if(s)return"n-resize"}switch(t){case"horizontal":return"ew-resize";case"intersection":return"move";case"vertical":return"ns-resize"}}function cC(){rr!==null&&(document.head.removeChild(rr),wh=null,rr=null)}function Ff(t,e){const n=lC(t,e);if(wh!==n){if(wh=n,rr===null){rr=document.createElement("style");const i=aC();i&&rr.setAttribute("nonce",i),document.head.appendChild(rr)}rr.innerHTML=`*{cursor: ${n}!important;}`}}function bS(t){return t.type==="keydown"}function CS(t){return t.type.startsWith("pointer")}function RS(t){return t.type.startsWith("mouse")}function Fu(t){if(CS(t)){if(t.isPrimary)return{x:t.clientX,y:t.clientY}}else if(RS(t))return{x:t.clientX,y:t.clientY};return{x:1/0,y:1/0}}function uC(){if(typeof matchMedia=="function")return matchMedia("(pointer:coarse)").matches?"coarse":"fine"}function fC(t,e,n){return t.x<e.x+e.width&&t.x+t.width>e.x&&t.y<e.y+e.height&&t.y+t.height>e.y}function dC(t,e){if(t===e)throw new Error("Cannot compare node with itself");const n={a:av(t),b:av(e)};let i;for(;n.a.at(-1)===n.b.at(-1);)t=n.a.pop(),e=n.b.pop(),i=t;Ve(i,"Stacking order can only be calculated for elements with a common ancestor");const r={a:ov(sv(n.a)),b:ov(sv(n.b))};if(r.a===r.b){const s=i.childNodes,o={a:n.a.at(-1),b:n.b.at(-1)};let a=s.length;for(;a--;){const l=s[a];if(l===o.a)return 1;if(l===o.b)return-1}}return Math.sign(r.a-r.b)}const hC=/\b(?:position|zIndex|opacity|transform|webkitTransform|mixBlendMode|filter|webkitFilter|isolation)\b/;function pC(t){var e;const n=getComputedStyle((e=PS(t))!==null&&e!==void 0?e:t).display;return n==="flex"||n==="inline-flex"}function mC(t){const e=getComputedStyle(t);return!!(e.position==="fixed"||e.zIndex!=="auto"&&(e.position!=="static"||pC(t))||+e.opacity<1||"transform"in e&&e.transform!=="none"||"webkitTransform"in e&&e.webkitTransform!=="none"||"mixBlendMode"in e&&e.mixBlendMode!=="normal"||"filter"in e&&e.filter!=="none"||"webkitFilter"in e&&e.webkitFilter!=="none"||"isolation"in e&&e.isolation==="isolate"||hC.test(e.willChange)||e.webkitOverflowScrolling==="touch")}function sv(t){let e=t.length;for(;e--;){const n=t[e];if(Ve(n,"Missing node"),mC(n))return n}return null}function ov(t){return t&&Number(getComputedStyle(t).zIndex)||0}function av(t){const e=[];for(;t;)e.push(t),t=PS(t);return e}function PS(t){const{parentNode:e}=t;return e&&e instanceof ShadowRoot?e.host:e}const LS=1,NS=2,DS=4,IS=8,gC=uC()==="coarse";let Kn=[],yo=!1,sr=new Map,ku=new Map;const $a=new Set;function vC(t,e,n,i,r){var s;const{ownerDocument:o}=e,a={direction:n,element:e,hitAreaMargins:i,setResizeHandlerState:r},l=(s=sr.get(o))!==null&&s!==void 0?s:0;return sr.set(o,l+1),$a.add(a),ru(),function(){var f;ku.delete(t),$a.delete(a);const h=(f=sr.get(o))!==null&&f!==void 0?f:1;if(sr.set(o,h-1),ru(),h===1&&sr.delete(o),Kn.includes(a)){const u=Kn.indexOf(a);u>=0&&Kn.splice(u,1),em(),r("up",!0,null)}}}function lv(t){const{target:e}=t,{x:n,y:i}=Fu(t);yo=!0,Jp({target:e,x:n,y:i}),ru(),Kn.length>0&&(su("down",t),t.preventDefault(),t.stopPropagation())}function na(t){const{x:e,y:n}=Fu(t);if(yo&&t.buttons===0&&(yo=!1,su("up",t)),!yo){const{target:i}=t;Jp({target:i,x:e,y:n})}su("move",t),em(),Kn.length>0&&t.preventDefault()}function bs(t){const{target:e}=t,{x:n,y:i}=Fu(t);ku.clear(),yo=!1,Kn.length>0&&t.preventDefault(),su("up",t),Jp({target:e,x:n,y:i}),em(),ru()}function Jp({target:t,x:e,y:n}){Kn.splice(0);let i=null;(t instanceof HTMLElement||t instanceof SVGElement)&&(i=t),$a.forEach(r=>{const{element:s,hitAreaMargins:o}=r,a=s.getBoundingClientRect(),{bottom:l,left:c,right:f,top:h}=a,u=gC?o.coarse:o.fine;if(e>=c-u&&e<=f+u&&n>=h-u&&n<=l+u){if(i!==null&&document.contains(i)&&s!==i&&!s.contains(i)&&!i.contains(s)&&dC(i,s)>0){let v=i,g=!1;for(;v&&!v.contains(s);){if(fC(v.getBoundingClientRect(),a)){g=!0;break}v=v.parentElement}if(g)return}Kn.push(r)}})}function kf(t,e){ku.set(t,e)}function em(){let t=!1,e=!1;Kn.forEach(i=>{const{direction:r}=i;r==="horizontal"?t=!0:e=!0});let n=0;ku.forEach(i=>{n|=i}),t&&e?Ff("intersection",n):t?Ff("horizontal",n):e?Ff("vertical",n):cC()}function ru(){sr.forEach((t,e)=>{const{body:n}=e;n.removeEventListener("contextmenu",bs),n.removeEventListener("pointerdown",lv),n.removeEventListener("pointerleave",na),n.removeEventListener("pointermove",na)}),window.removeEventListener("pointerup",bs),window.removeEventListener("pointercancel",bs),$a.size>0&&(yo?(Kn.length>0&&sr.forEach((t,e)=>{const{body:n}=e;t>0&&(n.addEventListener("contextmenu",bs),n.addEventListener("pointerleave",na),n.addEventListener("pointermove",na))}),window.addEventListener("pointerup",bs),window.addEventListener("pointercancel",bs)):sr.forEach((t,e)=>{const{body:n}=e;t>0&&(n.addEventListener("pointerdown",lv,{capture:!0}),n.addEventListener("pointermove",na))}))}function su(t,e){$a.forEach(n=>{const{setResizeHandlerState:i}=n,r=Kn.includes(n);i(t,r,e)})}function _C(){const[t,e]=xo(0);return nn(()=>e(n=>n+1),[])}function Ve(t,e){if(!t)throw console.error(e),Error(e)}const tm=10;function vs(t,e,n=tm){return t.toFixed(n)===e.toFixed(n)?0:t>e?1:-1}function Ti(t,e,n=tm){return vs(t,e,n)===0}function _n(t,e,n){return vs(t,e,n)===0}function xC(t,e,n){if(t.length!==e.length)return!1;for(let i=0;i<t.length;i++){const r=t[i],s=e[i];if(!_n(r,s,n))return!1}return!0}function ao({panelConstraints:t,panelIndex:e,size:n}){const i=t[e];Ve(i!=null,`Panel constraints not found for index ${e}`);let{collapsedSize:r=0,collapsible:s,maxSize:o=100,minSize:a=0}=i;if(vs(n,a)<0)if(s){const l=(r+a)/2;vs(n,l)<0?n=r:n=a}else n=a;return n=Math.min(o,n),n=parseFloat(n.toFixed(tm)),n}function pa({delta:t,initialLayout:e,panelConstraints:n,pivotIndices:i,prevLayout:r,trigger:s}){if(_n(t,0))return e;const o=[...e],[a,l]=i;Ve(a!=null,"Invalid first pivot index"),Ve(l!=null,"Invalid second pivot index");let c=0;if(s==="keyboard"){{const h=t<0?l:a,u=n[h];Ve(u,`Panel constraints not found for index ${h}`);const{collapsedSize:p=0,collapsible:v,minSize:g=0}=u;if(v){const m=e[h];if(Ve(m!=null,`Previous layout not found for panel index ${h}`),_n(m,p)){const d=g-m;vs(d,Math.abs(t))>0&&(t=t<0?0-d:d)}}}{const h=t<0?a:l,u=n[h];Ve(u,`No panel constraints found for index ${h}`);const{collapsedSize:p=0,collapsible:v,minSize:g=0}=u;if(v){const m=e[h];if(Ve(m!=null,`Previous layout not found for panel index ${h}`),_n(m,g)){const d=m-p;vs(d,Math.abs(t))>0&&(t=t<0?0-d:d)}}}}{const h=t<0?1:-1;let u=t<0?l:a,p=0;for(;;){const g=e[u];Ve(g!=null,`Previous layout not found for panel index ${u}`);const d=ao({panelConstraints:n,panelIndex:u,size:100})-g;if(p+=d,u+=h,u<0||u>=n.length)break}const v=Math.min(Math.abs(t),Math.abs(p));t=t<0?0-v:v}{let u=t<0?a:l;for(;u>=0&&u<n.length;){const p=Math.abs(t)-Math.abs(c),v=e[u];Ve(v!=null,`Previous layout not found for panel index ${u}`);const g=v-p,m=ao({panelConstraints:n,panelIndex:u,size:g});if(!_n(v,m)&&(c+=v-m,o[u]=m,c.toPrecision(3).localeCompare(Math.abs(t).toPrecision(3),void 0,{numeric:!0})>=0))break;t<0?u--:u++}}if(xC(r,o))return r;{const h=t<0?l:a,u=e[h];Ve(u!=null,`Previous layout not found for panel index ${h}`);const p=u+c,v=ao({panelConstraints:n,panelIndex:h,size:p});if(o[h]=v,!_n(v,p)){let g=p-v,d=t<0?l:a;for(;d>=0&&d<n.length;){const x=o[d];Ve(x!=null,`Previous layout not found for panel index ${d}`);const _=x+g,S=ao({panelConstraints:n,panelIndex:d,size:_});if(_n(x,S)||(g-=S-x,o[d]=S),_n(g,0))break;t>0?d--:d++}}}const f=o.reduce((h,u)=>u+h,0);return _n(f,100)?o:r}function yC({layout:t,panelsArray:e,pivotIndices:n}){let i=0,r=100,s=0,o=0;const a=n[0];Ve(a!=null,"No pivot index found"),e.forEach((h,u)=>{const{constraints:p}=h,{maxSize:v=100,minSize:g=0}=p;u===a?(i=g,r=v):(s+=g,o+=v)});const l=Math.min(r,100-s),c=Math.max(i,100-o),f=t[a];return{valueMax:l,valueMin:c,valueNow:f}}function Ya(t,e=document){return Array.from(e.querySelectorAll(`[data-panel-resize-handle-id][data-panel-group-id="${t}"]`))}function US(t,e,n=document){const r=Ya(t,n).findIndex(s=>s.getAttribute("data-panel-resize-handle-id")===e);return r??null}function OS(t,e,n){const i=US(t,e,n);return i!=null?[i,i+1]:[-1,-1]}function FS(t,e=document){var n;if(e instanceof HTMLElement&&(e==null||(n=e.dataset)===null||n===void 0?void 0:n.panelGroupId)==t)return e;const i=e.querySelector(`[data-panel-group][data-panel-group-id="${t}"]`);return i||null}function zu(t,e=document){const n=e.querySelector(`[data-panel-resize-handle-id="${t}"]`);return n||null}function SC(t,e,n,i=document){var r,s,o,a;const l=zu(e,i),c=Ya(t,i),f=l?c.indexOf(l):-1,h=(r=(s=n[f])===null||s===void 0?void 0:s.id)!==null&&r!==void 0?r:null,u=(o=(a=n[f+1])===null||a===void 0?void 0:a.id)!==null&&o!==void 0?o:null;return[h,u]}function EC({committedValuesRef:t,eagerValuesRef:e,groupId:n,layout:i,panelDataArray:r,panelGroupElement:s,setLayout:o}){sn({didWarnAboutMissingResizeHandle:!1}),ss(()=>{if(!s)return;const a=Ya(n,s);for(let l=0;l<r.length-1;l++){const{valueMax:c,valueMin:f,valueNow:h}=yC({layout:i,panelsArray:r,pivotIndices:[l,l+1]}),u=a[l];if(u!=null){const p=r[l];Ve(p,`No panel data found for index "${l}"`),u.setAttribute("aria-controls",p.id),u.setAttribute("aria-valuemax",""+Math.round(c)),u.setAttribute("aria-valuemin",""+Math.round(f)),u.setAttribute("aria-valuenow",h!=null?""+Math.round(h):"")}}return()=>{a.forEach((l,c)=>{l.removeAttribute("aria-controls"),l.removeAttribute("aria-valuemax"),l.removeAttribute("aria-valuemin"),l.removeAttribute("aria-valuenow")})}},[n,i,r,s]),rs(()=>{if(!s)return;const a=e.current;Ve(a,"Eager values not found");const{panelDataArray:l}=a,c=FS(n,s);Ve(c!=null,`No group found for id "${n}"`);const f=Ya(n,s);Ve(f,`No resize handles found for group id "${n}"`);const h=f.map(u=>{const p=u.getAttribute("data-panel-resize-handle-id");Ve(p,"Resize handle element has no handle id attribute");const[v,g]=SC(n,p,l,s);if(v==null||g==null)return()=>{};const m=d=>{if(!d.defaultPrevented)switch(d.key){case"Enter":{d.preventDefault();const x=l.findIndex(_=>_.id===v);if(x>=0){const _=l[x];Ve(_,`No panel data found for index ${x}`);const S=i[x],{collapsedSize:A=0,collapsible:E,minSize:y=0}=_.constraints;if(S!=null&&E){const D=pa({delta:_n(S,A)?y-A:A-S,initialLayout:i,panelConstraints:l.map(M=>M.constraints),pivotIndices:OS(n,p,s),prevLayout:i,trigger:"keyboard"});i!==D&&o(D)}}break}}};return u.addEventListener("keydown",m),()=>{u.removeEventListener("keydown",m)}});return()=>{h.forEach(u=>u())}},[s,t,e,n,i,r,o])}function cv(t,e){if(t.length!==e.length)return!1;for(let n=0;n<t.length;n++)if(t[n]!==e[n])return!1;return!0}function kS(t,e){const n=t==="horizontal",{x:i,y:r}=Fu(e);return n?i:r}function MC(t,e,n,i,r){const s=n==="horizontal",o=zu(e,r);Ve(o,`No resize handle element found for id "${e}"`);const a=o.getAttribute("data-panel-group-id");Ve(a,"Resize handle element has no group id attribute");let{initialCursorPosition:l}=i;const c=kS(n,t),f=FS(a,r);Ve(f,`No group element found for id "${a}"`);const h=f.getBoundingClientRect(),u=s?h.width:h.height;return(c-l)/u*100}function wC(t,e,n,i,r,s){if(bS(t)){const o=n==="horizontal";let a=0;t.shiftKey?a=100:r!=null?a=r:a=10;let l=0;switch(t.key){case"ArrowDown":l=o?0:a;break;case"ArrowLeft":l=o?-a:0;break;case"ArrowRight":l=o?a:0;break;case"ArrowUp":l=o?0:-a;break;case"End":l=100;break;case"Home":l=-100;break}return l}else return i==null?0:MC(t,e,n,i,s)}function TC({panelDataArray:t}){const e=Array(t.length),n=t.map(s=>s.constraints);let i=0,r=100;for(let s=0;s<t.length;s++){const o=n[s];Ve(o,`Panel constraints not found for index ${s}`);const{defaultSize:a}=o;a!=null&&(i++,e[s]=a,r-=a)}for(let s=0;s<t.length;s++){const o=n[s];Ve(o,`Panel constraints not found for index ${s}`);const{defaultSize:a}=o;if(a!=null)continue;const l=t.length-i,c=r/l;i++,e[s]=c,r-=c}return e}function Cs(t,e,n){e.forEach((i,r)=>{const s=t[r];Ve(s,`Panel data not found for index ${r}`);const{callbacks:o,constraints:a,id:l}=s,{collapsedSize:c=0,collapsible:f}=a,h=n[l];if(h==null||i!==h){n[l]=i;const{onCollapse:u,onExpand:p,onResize:v}=o;v&&v(i,h),f&&(u||p)&&(p&&(h==null||Ti(h,c))&&!Ti(i,c)&&p(),u&&(h==null||!Ti(h,c))&&Ti(i,c)&&u())}})}function Ol(t,e){if(t.length!==e.length)return!1;for(let n=0;n<t.length;n++)if(t[n]!=e[n])return!1;return!0}function AC({defaultSize:t,dragState:e,layout:n,panelData:i,panelIndex:r,precision:s=3}){const o=n[r];let a;return o==null?a=t!=null?t.toPrecision(s):"1":i.length===1?a="1":a=o.toPrecision(s),{flexBasis:0,flexGrow:a,flexShrink:1,overflow:"hidden",pointerEvents:e!==null?"none":void 0}}function bC(t,e=10){let n=null;return(...r)=>{n!==null&&clearTimeout(n),n=setTimeout(()=>{t(...r)},e)}}function uv(t){try{if(typeof localStorage<"u")t.getItem=e=>localStorage.getItem(e),t.setItem=(e,n)=>{localStorage.setItem(e,n)};else throw new Error("localStorage not supported in this environment")}catch(e){console.error(e),t.getItem=()=>null,t.setItem=()=>{}}}function zS(t){return`react-resizable-panels:${t}`}function BS(t){return t.map(e=>{const{constraints:n,id:i,idIsFromProps:r,order:s}=e;return r?i:s?`${s}:${JSON.stringify(n)}`:JSON.stringify(n)}).sort((e,n)=>e.localeCompare(n)).join(",")}function HS(t,e){try{const n=zS(t),i=e.getItem(n);if(i){const r=JSON.parse(i);if(typeof r=="object"&&r!=null)return r}}catch{}return null}function CC(t,e,n){var i,r;const s=(i=HS(t,n))!==null&&i!==void 0?i:{},o=BS(e);return(r=s[o])!==null&&r!==void 0?r:null}function RC(t,e,n,i,r){var s;const o=zS(t),a=BS(e),l=(s=HS(t,r))!==null&&s!==void 0?s:{};l[a]={expandToSizes:Object.fromEntries(n.entries()),layout:i};try{r.setItem(o,JSON.stringify(l))}catch(c){console.error(c)}}function fv({layout:t,panelConstraints:e}){const n=[...t],i=n.reduce((s,o)=>s+o,0);if(n.length!==e.length)throw Error(`Invalid ${e.length} panel layout: ${n.map(s=>`${s}%`).join(", ")}`);if(!_n(i,100)&&n.length>0)for(let s=0;s<e.length;s++){const o=n[s];Ve(o!=null,`No layout data found for index ${s}`);const a=100/i*o;n[s]=a}let r=0;for(let s=0;s<e.length;s++){const o=n[s];Ve(o!=null,`No layout data found for index ${s}`);const a=ao({panelConstraints:e,panelIndex:s,size:o});o!=a&&(r+=o-a,n[s]=a)}if(!_n(r,0))for(let s=0;s<e.length;s++){const o=n[s];Ve(o!=null,`No layout data found for index ${s}`);const a=o+r,l=ao({panelConstraints:e,panelIndex:s,size:a});if(o!==l&&(r-=l-o,n[s]=l,_n(r,0)))break}return n}const PC=100,ma={getItem:t=>(uv(ma),ma.getItem(t)),setItem:(t,e)=>{uv(ma),ma.setItem(t,e)}},dv={};function GS({autoSaveId:t=null,children:e,className:n="",direction:i,forwardedRef:r,id:s=null,onLayout:o=null,keyboardResizeBy:a=null,storage:l=ma,style:c,tagName:f="div",...h}){const u=Qp(s),p=sn(null),[v,g]=xo(null),[m,d]=xo([]),x=_C(),_=sn({}),S=sn(new Map),A=sn(0),E=sn({autoSaveId:t,direction:i,dragState:v,id:u,keyboardResizeBy:a,onLayout:o,storage:l}),y=sn({layout:m,panelDataArray:[],panelDataArrayChanged:!1});sn({didLogIdAndOrderWarning:!1,didLogPanelConstraintsWarning:!1,prevPanelIds:[]}),wS(r,()=>({getId:()=>E.current.id,getLayout:()=>{const{layout:O}=y.current;return O},setLayout:O=>{const{onLayout:X}=E.current,{layout:J,panelDataArray:ie}=y.current,te=fv({layout:O,panelConstraints:ie.map(pe=>pe.constraints)});cv(J,te)||(d(te),y.current.layout=te,X&&X(te),Cs(ie,te,_.current))}}),[]),ss(()=>{E.current.autoSaveId=t,E.current.direction=i,E.current.dragState=v,E.current.id=u,E.current.onLayout=o,E.current.storage=l}),EC({committedValuesRef:E,eagerValuesRef:y,groupId:u,layout:m,panelDataArray:y.current.panelDataArray,setLayout:d,panelGroupElement:p.current}),rs(()=>{const{panelDataArray:O}=y.current;if(t){if(m.length===0||m.length!==O.length)return;let X=dv[t];X==null&&(X=bC(RC,PC),dv[t]=X);const J=[...O],ie=new Map(S.current);X(t,J,ie,m,l)}},[t,m,l]),rs(()=>{});const D=nn(O=>{const{onLayout:X}=E.current,{layout:J,panelDataArray:ie}=y.current;if(O.constraints.collapsible){const te=ie.map(Ie=>Ie.constraints),{collapsedSize:pe=0,panelSize:xe,pivotIndices:_e}=Hr(ie,O,J);if(Ve(xe!=null,`Panel size not found for panel "${O.id}"`),!Ti(xe,pe)){S.current.set(O.id,xe);const j=Ys(ie,O)===ie.length-1?xe-pe:pe-xe,Oe=pa({delta:j,initialLayout:J,panelConstraints:te,pivotIndices:_e,prevLayout:J,trigger:"imperative-api"});Ol(J,Oe)||(d(Oe),y.current.layout=Oe,X&&X(Oe),Cs(ie,Oe,_.current))}}},[]),M=nn((O,X)=>{const{onLayout:J}=E.current,{layout:ie,panelDataArray:te}=y.current;if(O.constraints.collapsible){const pe=te.map(Ee=>Ee.constraints),{collapsedSize:xe=0,panelSize:_e=0,minSize:Ie=0,pivotIndices:j}=Hr(te,O,ie),Oe=X??Ie;if(Ti(_e,xe)){const Ee=S.current.get(O.id),Le=Ee!=null&&Ee>=Oe?Ee:Oe,it=Ys(te,O)===te.length-1?_e-Le:Le-_e,Ae=pa({delta:it,initialLayout:ie,panelConstraints:pe,pivotIndices:j,prevLayout:ie,trigger:"imperative-api"});Ol(ie,Ae)||(d(Ae),y.current.layout=Ae,J&&J(Ae),Cs(te,Ae,_.current))}}},[]),T=nn(O=>{const{layout:X,panelDataArray:J}=y.current,{panelSize:ie}=Hr(J,O,X);return Ve(ie!=null,`Panel size not found for panel "${O.id}"`),ie},[]),H=nn((O,X)=>{const{panelDataArray:J}=y.current,ie=Ys(J,O);return AC({defaultSize:X,dragState:v,layout:m,panelData:J,panelIndex:ie})},[v,m]),F=nn(O=>{const{layout:X,panelDataArray:J}=y.current,{collapsedSize:ie=0,collapsible:te,panelSize:pe}=Hr(J,O,X);return Ve(pe!=null,`Panel size not found for panel "${O.id}"`),te===!0&&Ti(pe,ie)},[]),Q=nn(O=>{const{layout:X,panelDataArray:J}=y.current,{collapsedSize:ie=0,collapsible:te,panelSize:pe}=Hr(J,O,X);return Ve(pe!=null,`Panel size not found for panel "${O.id}"`),!te||vs(pe,ie)>0},[]),L=nn(O=>{const{panelDataArray:X}=y.current;X.push(O),X.sort((J,ie)=>{const te=J.order,pe=ie.order;return te==null&&pe==null?0:te==null?-1:pe==null?1:te-pe}),y.current.panelDataArrayChanged=!0,x()},[x]);ss(()=>{if(y.current.panelDataArrayChanged){y.current.panelDataArrayChanged=!1;const{autoSaveId:O,onLayout:X,storage:J}=E.current,{layout:ie,panelDataArray:te}=y.current;let pe=null;if(O){const _e=CC(O,te,J);_e&&(S.current=new Map(Object.entries(_e.expandToSizes)),pe=_e.layout)}pe==null&&(pe=TC({panelDataArray:te}));const xe=fv({layout:pe,panelConstraints:te.map(_e=>_e.constraints)});cv(ie,xe)||(d(xe),y.current.layout=xe,X&&X(xe),Cs(te,xe,_.current))}}),ss(()=>{const O=y.current;return()=>{O.layout=[]}},[]);const k=nn(O=>{let X=!1;const J=p.current;return J&&window.getComputedStyle(J,null).getPropertyValue("direction")==="rtl"&&(X=!0),function(te){te.preventDefault();const pe=p.current;if(!pe)return()=>null;const{direction:xe,dragState:_e,id:Ie,keyboardResizeBy:j,onLayout:Oe}=E.current,{layout:Ee,panelDataArray:Le}=y.current,{initialLayout:we}=_e??{},it=OS(Ie,O,pe);let Ae=wC(te,O,xe,_e,j,pe);const R=xe==="horizontal";R&&X&&(Ae=-Ae);const w=Le.map(se=>se.constraints),$=pa({delta:Ae,initialLayout:we??Ee,panelConstraints:w,pivotIndices:it,prevLayout:Ee,trigger:bS(te)?"keyboard":"mouse-or-touch"}),ae=!Ol(Ee,$);(CS(te)||RS(te))&&A.current!=Ae&&(A.current=Ae,!ae&&Ae!==0?R?kf(O,Ae<0?LS:NS):kf(O,Ae<0?DS:IS):kf(O,0)),ae&&(d($),y.current.layout=$,Oe&&Oe($),Cs(Le,$,_.current))}},[]),V=nn((O,X)=>{const{onLayout:J}=E.current,{layout:ie,panelDataArray:te}=y.current,pe=te.map(Ee=>Ee.constraints),{panelSize:xe,pivotIndices:_e}=Hr(te,O,ie);Ve(xe!=null,`Panel size not found for panel "${O.id}"`);const j=Ys(te,O)===te.length-1?xe-X:X-xe,Oe=pa({delta:j,initialLayout:ie,panelConstraints:pe,pivotIndices:_e,prevLayout:ie,trigger:"imperative-api"});Ol(ie,Oe)||(d(Oe),y.current.layout=Oe,J&&J(Oe),Cs(te,Oe,_.current))},[]),Z=nn((O,X)=>{const{layout:J,panelDataArray:ie}=y.current,{collapsedSize:te=0,collapsible:pe}=X,{collapsedSize:xe=0,collapsible:_e,maxSize:Ie=100,minSize:j=0}=O.constraints,{panelSize:Oe}=Hr(ie,O,J);Oe!=null&&(pe&&_e&&Ti(Oe,te)?Ti(te,xe)||V(O,xe):Oe<j?V(O,j):Oe>Ie&&V(O,Ie))},[V]),N=nn((O,X)=>{const{direction:J}=E.current,{layout:ie}=y.current;if(!p.current)return;const te=zu(O,p.current);Ve(te,`Drag handle element not found for id "${O}"`);const pe=kS(J,X);g({dragHandleId:O,dragHandleRect:te.getBoundingClientRect(),initialCursorPosition:pe,initialLayout:ie})},[]),z=nn(()=>{g(null)},[]),W=nn(O=>{const{panelDataArray:X}=y.current,J=Ys(X,O);J>=0&&(X.splice(J,1),delete _.current[O.id],y.current.panelDataArrayChanged=!0,x())},[x]),ee=nC(()=>({collapsePanel:D,direction:i,dragState:v,expandPanel:M,getPanelSize:T,getPanelStyle:H,groupId:u,isPanelCollapsed:F,isPanelExpanded:Q,reevaluatePanelConstraints:Z,registerPanel:L,registerResizeHandle:k,resizePanel:V,startDragging:N,stopDragging:z,unregisterPanel:W,panelGroupElement:p.current}),[D,v,i,M,T,H,u,F,Q,Z,L,k,V,N,z,W]),ne={display:"flex",flexDirection:i==="horizontal"?"row":"column",height:"100%",overflow:"hidden",width:"100%"};return No(Ou.Provider,{value:ee},No(f,{...h,children:e,className:n,id:s,ref:p,style:{...ne,...c},"data-panel-group":"","data-panel-group-direction":i,"data-panel-group-id":u}))}const VS=ES((t,e)=>No(GS,{...t,forwardedRef:e}));GS.displayName="PanelGroup";VS.displayName="forwardRef(PanelGroup)";function Ys(t,e){return t.findIndex(n=>n===e||n.id===e.id)}function Hr(t,e,n){const i=Ys(t,e),s=i===t.length-1?[i-1,i]:[i,i+1],o=n[i];return{...e.constraints,panelSize:o,pivotIndices:s}}function LC({disabled:t,handleId:e,resizeHandler:n,panelGroupElement:i}){rs(()=>{if(t||n==null||i==null)return;const r=zu(e,i);if(r==null)return;const s=o=>{if(!o.defaultPrevented)switch(o.key){case"ArrowDown":case"ArrowLeft":case"ArrowRight":case"ArrowUp":case"End":case"Home":{o.preventDefault(),n(o);break}case"F6":{o.preventDefault();const a=r.getAttribute("data-panel-group-id");Ve(a,`No group element found for id "${a}"`);const l=Ya(a,i),c=US(a,e,i);Ve(c!==null,`No resize element found for id "${e}"`);const f=o.shiftKey?c>0?c-1:l.length-1:c+1<l.length?c+1:0;l[f].focus();break}}};return r.addEventListener("keydown",s),()=>{r.removeEventListener("keydown",s)}},[i,t,e,n])}function WS({children:t=null,className:e="",disabled:n=!1,hitAreaMargins:i,id:r,onBlur:s,onDragging:o,onFocus:a,style:l={},tabIndex:c=0,tagName:f="div",...h}){var u,p;const v=sn(null),g=sn({onDragging:o});rs(()=>{g.current.onDragging=o});const m=MS(Ou);if(m===null)throw Error("PanelResizeHandle components must be rendered within a PanelGroup container");const{direction:d,groupId:x,registerResizeHandle:_,startDragging:S,stopDragging:A,panelGroupElement:E}=m,y=Qp(r),[D,M]=xo("inactive"),[T,H]=xo(!1),[F,Q]=xo(null),L=sn({state:D});ss(()=>{L.current.state=D}),rs(()=>{if(n)Q(null);else{const N=_(y);Q(()=>N)}},[n,y,_]);const k=(u=i?.coarse)!==null&&u!==void 0?u:15,V=(p=i?.fine)!==null&&p!==void 0?p:5;return rs(()=>{if(n||F==null)return;const N=v.current;return Ve(N,"Element ref not attached"),vC(y,N,d,{coarse:k,fine:V},(W,ee,ne)=>{if(ee)switch(W){case"down":{M("drag"),Ve(ne,'Expected event to be defined for "down" action'),S(y,ne);const{onDragging:O}=g.current;O&&O(!0);break}case"move":{const{state:O}=L.current;O!=="drag"&&M("hover"),Ve(ne,'Expected event to be defined for "move" action'),F(ne);break}case"up":{M("hover"),A();const{onDragging:O}=g.current;O&&O(!1);break}}else M("inactive")})},[k,d,n,V,_,y,F,S,A]),LC({disabled:n,handleId:y,resizeHandler:F,panelGroupElement:E}),No(f,{...h,children:t,className:e,id:r,onBlur:()=>{H(!1),s?.()},onFocus:()=>{H(!0),a?.()},ref:v,role:"separator",style:{...{touchAction:"none",userSelect:"none"},...l},tabIndex:c,"data-panel-group-direction":d,"data-panel-group-id":x,"data-resize-handle":"","data-resize-handle-active":D==="drag"?"pointer":T?"keyboard":void 0,"data-resize-handle-state":D,"data-panel-resize-handle-enabled":!n,"data-panel-resize-handle-id":y})}WS.displayName="PanelResizeHandle";const NC={low:{main:10,tile:2},std:{main:15,tile:5},high:{main:30,tile:10}},DC=10,IC={head:"Head RGB",left:"Left wrist",right:"Right wrist",depth:"Head depth",stereo_l:"Head stereo L",stereo_r:"Head stereo R"};function zf({cam:t,main:e,onClick:n}){const i=I.useRef(null),[r,s]=I.useState(!!ht.cams[t].bmp);Or(500),I.useEffect(()=>{const l=i.current,c=()=>{const u=ht.cams[t],p=Math.min(devicePixelRatio||1,2),v=Math.round(l.clientWidth*p),g=Math.round(l.clientHeight*p);if(!v||!g)return;(l.width!==v||l.height!==g)&&(l.width=v,l.height=g);const m=l.getContext("2d");if(m.clearRect(0,0,v,g),s(!!u.bmp),!u.bmp)return;const d=Math.min(v/u.bmp.width,g/u.bmp.height),x=u.bmp.width*d,_=u.bmp.height*d;m.imageSmoothingQuality="high",m.drawImage(u.bmp,(v-x)/2,(g-_)/2,x,_)};c();const f=new ResizeObserver(c);f.observe(l);const h=ht.subFrame(u=>{u===t&&c()});return()=>{f.disconnect(),h()}},[t]);const o=ht.fresh(t),a=ht.cams[t];return C.jsxs("div",{className:"feed"+(e?" main":""),onClick:n,title:n?"Click: show it big":void 0,children:[C.jsx("canvas",{ref:i}),!r&&C.jsx("span",{className:"none",children:"no frames"}),C.jsx("span",{className:"tag l",children:IC[t]}),o&&C.jsxs("span",{className:"tag r num",children:[ht.fps(t).toFixed(0)," fps · ",a.age," ms"]})]})}function UC(){const[t,e]=I.useState(()=>an.get("camq","std")),[n,i]=I.useState(()=>an.get("headv","head")),[r,s]=I.useState(()=>{const u=an.get("camslots",["head","left","right"]);return Array.isArray(u)&&[...u].sort().join()==="head,left,right"?u:["head","left","right"]}),o=u=>r[u]==="head"?n:r[u];Kp(()=>{const u=NC[t],p={};let v=0;return r.forEach((g,m)=>{const d=o(m);let x=m===0?u.main:u.tile;d!=="head"&&(x=Math.min(x,DC)),d==="depth"?v=x:p[d]=x}),{cams:p,depth:v}},[t,n,r]);const a=nt(u=>u.health.robot)||{};Or(1e3);const l=["head","left","right","depth","stereo_l","stereo_r"].some(u=>ht.fresh(u,3e3)),c=a.feed?a.feed!=="running"?a.feed:l?null:"frames":"wait",f=c?{title:{wait:"Waiting for the robot…",starting:"Robot data starting…",restart:"Robot data restarting…",down:"Robot data down",off:"Robot data off",frames:"Waiting for frames…"}[c]||"Robot data "+c,text:{wait:"",starting:"Opening the GDK on the robot (about 2 s).",restart:"A fresh feed process sheds the odometry reader (about 2 s).",down:(a.why||"")+" · the console retries by itself.",off:a.why||"",frames:"The cameras send only while this pane is on screen."}[c],kind:c==="down"?"err":void 0}:null,h=u=>{const p=[...r];[p[0],p[u]]=[p[u],p[0]],s(p),an.set("camslots",p)};return C.jsx(Zp,{id:"p-cams",title:"Cameras",headClass:"camph",notice:f,tools:C.jsxs(C.Fragment,{children:[C.jsx(iu,{value:t,onChange:u=>{e(u),an.set("camq",u)},title:"Frame rate: main view / small views. The robot sends its own JPEGs; this laptop decodes them.",options:[["low","Low"],["std","Std"],["high","High"]]}),C.jsx(iu,{value:n,onChange:u=>{i(u),an.set("headv",u)},title:"Which head camera the head view shows. Depth: 320x200, coloured on this laptop (not registered to the colour view). Stereo: 1920x1536, ~0.5 MB a frame, so at most 10 fps",options:[["head","RGB"],["depth","Depth"],["stereo_l","SL","Head stereo left, 1920x1536"],["stereo_r","SR","Head stereo right, 1920x1536"]]})]}),children:C.jsxs("div",{className:"pbody cams",children:[C.jsx(zf,{cam:o(0),main:!0}),C.jsxs("div",{className:"feeds",children:[C.jsx(zf,{cam:o(1),onClick:()=>h(1)}),C.jsx(zf,{cam:o(2),onClick:()=>h(2)})]})]})})}const Bf={default:"#52525b",rookie:"#ec4899",burnout:"#b45309",hothead:"#7c3aed",synthetic:"#1e3a8a"};function jS(t,e){if(!t)return Bf.default;try{const n=localStorage.getItem("accent:"+t);if(n)return JSON.parse(n)}catch{}return Bf[t]||Bf[(e.find(n=>n.id===t)||{}).base||""]||"#ec4899"}function OC({text:t}){return C.jsx(C.Fragment,{children:OT(t).map((e,n)=>e.hit?C.jsx("mark",{children:e.t},n):C.jsx("span",{children:e.t},n))})}function FC({it:t}){const e=t.chips.length?C.jsx("div",{className:"meta",children:t.chips.map((n,i)=>n.cls==="play"?C.jsx("span",{className:"play",title:"The reply as the speaker got it (silence where audio arrived late). Click: play here; right-click: save",onClick:r=>{new Audio(n.src).play().catch(()=>{r.target.textContent="not found (rotated out?)"})},onContextMenu:r=>{r.preventDefault();const s=document.createElement("a");s.href=n.src,s.download=n.src.split("/").pop(),s.click()},children:n.t},i):C.jsx("span",{className:n.cls,children:n.t},i))}):null;return t.kind==="cust"||t.kind==="bot"?C.jsxs("div",{className:"b "+t.kind,children:[C.jsx(OC,{text:t.text}),e]}):t.kind==="partial"?C.jsx("div",{className:"b partial",children:t.text}):C.jsxs("div",{className:"sys "+(t.kind==="sys"?"":t.kind),children:[C.jsx("b",{children:t.label}),C.jsx("span",{children:t.text}),C.jsx("span",{className:"t",children:t.ts})]})}function kC(){Or(250);const t=nl(),e=t-30,n=i=>(i-e)/30*100;return C.jsxs("div",{className:"tl",children:[Te.segs.filter(i=>(i.b??t)>=e).map((i,r)=>i.k==="x"?C.jsx("i",{className:"x",style:{left:n(i.a).toFixed(2)+"%"}},r):C.jsx("i",{className:i.k,style:{left:Math.max(0,n(i.a)).toFixed(2)+"%",width:Math.max(.4,n(i.b??t)-Math.max(0,n(i.a))).toFixed(2)+"%"}},r)),C.jsx("span",{children:"30s"})]})}const zC={customer:"customer speaking",thinking:"thinking",speaking:"speaking",idle:"listening"};function BC(){nt(y=>y.convVersion);const t=nt(y=>y.session),e=nt(y=>y.personas),n=nt(y=>y.health),i=nt(y=>y.llmUrl),[r,s]=I.useState(()=>!!an.get("convmode",0)),[o,a]=I.useState({tools:!0,system:!0,err:!0});I.useEffect(()=>il(y=>y==="t"?(s(D=>(an.set("convmode",D?0:1),!D)),!0):!1),[]);const l=I.useRef(null),c=I.useRef(!0);I.useLayoutEffect(()=>{const y=l.current;y&&c.current&&(y.scrollTop=y.scrollHeight)});const f=e.find(y=>y.id===Te.live.persona),h=gy(f,Te.live.role),u=Te.items.filter(y=>y.kind==="cust"||y.kind==="bot"||y.kind==="partial"||r&&(y.kind==="tools"?o.tools:y.kind==="err"?o.err:o.system)),p=!t.live&&!t.busy,v=t.live&&t.ready===!1,g=p&&t.ended,m=!!(n.llm&&!n.llm.ok&&(n.procs||{}).voice),d=Te.items.some(y=>y.kind==="cust"||y.kind==="bot"),x=g?"crashed":p?"none":t.busy?"busy":v?"warming":m?"llm":d?null:"empty",_=x?x==="llm"?{title:"LLM not responding",text:"The customer can keep talking; replies resume when it is back.",m:`${n.llm.err||"no answer"} from ${i.replace(/^https?:\/\//,"")}`,kind:"warn"}:{title:{crashed:"Session ended: the voice loop crashed",none:"No session running",busy:`Session ${t.busy}…`,warming:"Starting: not listening yet",empty:"No conversation yet"}[x],text:{crashed:`${t.ended?.why}. Go live (Setup, S) to start it again.`,none:"Start one in Setup (S): pick a persona and a scenario, then Go live.",busy:"",warming:'Loading speech models (about 30 s). The robot says "Voice loop ready." when it is listening.',empty:"The robot answers when a customer speaks."}[x],m:x==="empty"?"mic live · waiting for speech":void 0,kind:x==="crashed"?"warn":void 0}:null,S=t.live?Te.mic:null,A=Te.front,E=y=>Math.max(0,Math.min(100,y))+"%";return C.jsxs(Zp,{id:"p-conv",title:"Conversation",notice:_,className:m&&!p?"amberline":"",tools:C.jsx(iu,{value:r?"trace":"chat",title:"Chat / Full trace (T)",onChange:y=>{s(y==="trace"),an.set("convmode",y==="trace"?1:0)},options:[["chat","Chat"],["trace","Full trace"]]}),children:[C.jsxs("div",{className:"who",style:{"--persona":jS(Te.live.persona,e)},children:[C.jsx("div",{className:"av",children:f?f.name.replace(/^The /,"")[0]:"?"}),C.jsxs("div",{className:"nm",children:[C.jsx("b",{children:f?f.name:"—"})," ",C.jsx("span",{style:{color:"var(--mute)"},children:Te.live.role?Te.live.role.replace(/_/g," "):""}),C.jsx("div",{className:"sub",children:f?`${h.length} boost words${Te.live.vocabN!=null?` · ${Te.live.vocabN} in the recogniser`:""}`:"waiting for the voice loop"})]}),C.jsx("span",{className:"speak "+Te.phase,children:zC[Te.phase]})]}),r&&C.jsxs("div",{className:"filters",children:["show ",C.jsx("button",{className:"on",disabled:!0,children:"speech"}),["tools","system","err"].map(y=>C.jsxs("button",{className:o[y]?"on":"",onClick:()=>a({...o,[y]:!o[y]}),children:[y==="err"?"errors":y,y==="err"&&Te.errN>0&&C.jsx("i",{className:"n",children:Te.errN})]},y))]}),C.jsx("div",{className:"log",ref:l,onScroll:y=>{const D=y.currentTarget;c.current=D.scrollHeight-D.scrollTop-D.clientHeight<40},children:u.map(y=>C.jsx(FC,{it:y},y.id))}),h.length>0&&C.jsx("div",{className:"heard",title:"The persona's boost words; the ones heard so far are marked",children:h.slice(0,40).map(y=>C.jsx("span",{className:"word"+(Te.heard.has(y.toLowerCase())?" hit":""),children:y},y))}),C.jsxs("div",{className:"voice",children:[C.jsxs("div",{className:"meters",children:[C.jsxs("div",{children:["Mic ",C.jsx("b",{className:"num",children:S?S.db.toFixed(0)+" dB":"–"})]}),C.jsxs("div",{children:["Speech ",C.jsx("b",{className:"num",children:S?S.p.toFixed(2):"–"})]}),C.jsxs("div",{children:["Board ",C.jsx("b",{className:"num",children:A?.cpu!=null?A.cpu.toFixed(0)+"%":"–"})]}),C.jsxs("div",{children:["Robot ",C.jsx("b",{children:Te.phase==="speaking"?"speaking":"idle"})]}),C.jsx("div",{className:"bar",children:C.jsx("i",{style:{width:S?E((S.db+60)/60*100):0}})}),C.jsx("div",{className:"bar",children:C.jsx("i",{style:{width:S?E(S.p*100):0}})}),C.jsx("div",{className:"bar",children:C.jsx("i",{style:{width:A?.cpu!=null?E(A.cpu):0}})}),C.jsx("div",{className:"bar",children:C.jsx("i",{style:{width:Te.phase==="speaking"?"100%":0,background:"var(--persona)"}})})]}),C.jsx(kC,{})]})]})}/**
 * @license
 * Copyright 2010-2023 Three.js Authors
 * SPDX-License-Identifier: MIT
 */const nm="160",Rs={ROTATE:0,DOLLY:1,PAN:2},Ps={ROTATE:0,PAN:1,DOLLY_PAN:2,DOLLY_ROTATE:3},HC=0,hv=1,GC=2,XS=1,VC=2,Ei=3,Cr=0,hn=1,Ai=2,yr=0,So=1,pv=2,mv=3,gv=4,WC=5,Kr=100,jC=101,XC=102,vv=103,_v=104,$C=200,YC=201,qC=202,KC=203,Th=204,Ah=205,ZC=206,QC=207,JC=208,eR=209,tR=210,nR=211,iR=212,rR=213,sR=214,oR=0,aR=1,lR=2,ou=3,cR=4,uR=5,fR=6,dR=7,$S=0,hR=1,pR=2,Sr=0,mR=1,gR=2,vR=3,_R=4,xR=5,yR=6,YS=300,Do=301,Io=302,bh=303,Ch=304,Bu=306,Rh=1e3,Xn=1001,Ph=1002,Kt=1003,xv=1004,Hf=1005,Ln=1006,SR=1007,qa=1008,Er=1009,ER=1010,MR=1011,im=1012,qS=1013,lr=1014,cr=1015,Ka=1016,KS=1017,ZS=1018,os=1020,wR=1021,$n=1023,TR=1024,AR=1025,as=1026,Uo=1027,bR=1028,QS=1029,CR=1030,JS=1031,eE=1033,Gf=33776,Vf=33777,Wf=33778,jf=33779,yv=35840,Sv=35841,Ev=35842,Mv=35843,tE=36196,wv=37492,Tv=37496,Av=37808,bv=37809,Cv=37810,Rv=37811,Pv=37812,Lv=37813,Nv=37814,Dv=37815,Iv=37816,Uv=37817,Ov=37818,Fv=37819,kv=37820,zv=37821,Xf=36492,Bv=36494,Hv=36495,RR=36283,Gv=36284,Vv=36285,Wv=36286,nE=3e3,ls=3001,PR=3200,LR=3201,iE=0,NR=1,Dn="",Nt="srgb",Bi="srgb-linear",rm="display-p3",Hu="display-p3-linear",au="linear",ct="srgb",lu="rec709",cu="p3",Ls=7680,jv=519,DR=512,IR=513,UR=514,rE=515,OR=516,FR=517,kR=518,zR=519,Xv=35044,$v="300 es",Lh=1035,Ri=2e3,uu=2001;class Es{addEventListener(e,n){this._listeners===void 0&&(this._listeners={});const i=this._listeners;i[e]===void 0&&(i[e]=[]),i[e].indexOf(n)===-1&&i[e].push(n)}hasEventListener(e,n){if(this._listeners===void 0)return!1;const i=this._listeners;return i[e]!==void 0&&i[e].indexOf(n)!==-1}removeEventListener(e,n){if(this._listeners===void 0)return;const r=this._listeners[e];if(r!==void 0){const s=r.indexOf(n);s!==-1&&r.splice(s,1)}}dispatchEvent(e){if(this._listeners===void 0)return;const i=this._listeners[e.type];if(i!==void 0){e.target=this;const r=i.slice(0);for(let s=0,o=r.length;s<o;s++)r[s].call(this,e);e.target=null}}}const Gt=["00","01","02","03","04","05","06","07","08","09","0a","0b","0c","0d","0e","0f","10","11","12","13","14","15","16","17","18","19","1a","1b","1c","1d","1e","1f","20","21","22","23","24","25","26","27","28","29","2a","2b","2c","2d","2e","2f","30","31","32","33","34","35","36","37","38","39","3a","3b","3c","3d","3e","3f","40","41","42","43","44","45","46","47","48","49","4a","4b","4c","4d","4e","4f","50","51","52","53","54","55","56","57","58","59","5a","5b","5c","5d","5e","5f","60","61","62","63","64","65","66","67","68","69","6a","6b","6c","6d","6e","6f","70","71","72","73","74","75","76","77","78","79","7a","7b","7c","7d","7e","7f","80","81","82","83","84","85","86","87","88","89","8a","8b","8c","8d","8e","8f","90","91","92","93","94","95","96","97","98","99","9a","9b","9c","9d","9e","9f","a0","a1","a2","a3","a4","a5","a6","a7","a8","a9","aa","ab","ac","ad","ae","af","b0","b1","b2","b3","b4","b5","b6","b7","b8","b9","ba","bb","bc","bd","be","bf","c0","c1","c2","c3","c4","c5","c6","c7","c8","c9","ca","cb","cc","cd","ce","cf","d0","d1","d2","d3","d4","d5","d6","d7","d8","d9","da","db","dc","dd","de","df","e0","e1","e2","e3","e4","e5","e6","e7","e8","e9","ea","eb","ec","ed","ee","ef","f0","f1","f2","f3","f4","f5","f6","f7","f8","f9","fa","fb","fc","fd","fe","ff"],Mc=Math.PI/180,Nh=180/Math.PI;function sl(){const t=Math.random()*4294967295|0,e=Math.random()*4294967295|0,n=Math.random()*4294967295|0,i=Math.random()*4294967295|0;return(Gt[t&255]+Gt[t>>8&255]+Gt[t>>16&255]+Gt[t>>24&255]+"-"+Gt[e&255]+Gt[e>>8&255]+"-"+Gt[e>>16&15|64]+Gt[e>>24&255]+"-"+Gt[n&63|128]+Gt[n>>8&255]+"-"+Gt[n>>16&255]+Gt[n>>24&255]+Gt[i&255]+Gt[i>>8&255]+Gt[i>>16&255]+Gt[i>>24&255]).toLowerCase()}function Zt(t,e,n){return Math.max(e,Math.min(n,t))}function BR(t,e){return(t%e+e)%e}function $f(t,e,n){return(1-n)*t+n*e}function Yv(t){return(t&t-1)===0&&t!==0}function Dh(t){return Math.pow(2,Math.floor(Math.log(t)/Math.LN2))}function ia(t,e){switch(e.constructor){case Float32Array:return t;case Uint32Array:return t/4294967295;case Uint16Array:return t/65535;case Uint8Array:return t/255;case Int32Array:return Math.max(t/2147483647,-1);case Int16Array:return Math.max(t/32767,-1);case Int8Array:return Math.max(t/127,-1);default:throw new Error("Invalid component type.")}}function tn(t,e){switch(e.constructor){case Float32Array:return t;case Uint32Array:return Math.round(t*4294967295);case Uint16Array:return Math.round(t*65535);case Uint8Array:return Math.round(t*255);case Int32Array:return Math.round(t*2147483647);case Int16Array:return Math.round(t*32767);case Int8Array:return Math.round(t*127);default:throw new Error("Invalid component type.")}}const HR={DEG2RAD:Mc};class ze{constructor(e=0,n=0){ze.prototype.isVector2=!0,this.x=e,this.y=n}get width(){return this.x}set width(e){this.x=e}get height(){return this.y}set height(e){this.y=e}set(e,n){return this.x=e,this.y=n,this}setScalar(e){return this.x=e,this.y=e,this}setX(e){return this.x=e,this}setY(e){return this.y=e,this}setComponent(e,n){switch(e){case 0:this.x=n;break;case 1:this.y=n;break;default:throw new Error("index is out of range: "+e)}return this}getComponent(e){switch(e){case 0:return this.x;case 1:return this.y;default:throw new Error("index is out of range: "+e)}}clone(){return new this.constructor(this.x,this.y)}copy(e){return this.x=e.x,this.y=e.y,this}add(e){return this.x+=e.x,this.y+=e.y,this}addScalar(e){return this.x+=e,this.y+=e,this}addVectors(e,n){return this.x=e.x+n.x,this.y=e.y+n.y,this}addScaledVector(e,n){return this.x+=e.x*n,this.y+=e.y*n,this}sub(e){return this.x-=e.x,this.y-=e.y,this}subScalar(e){return this.x-=e,this.y-=e,this}subVectors(e,n){return this.x=e.x-n.x,this.y=e.y-n.y,this}multiply(e){return this.x*=e.x,this.y*=e.y,this}multiplyScalar(e){return this.x*=e,this.y*=e,this}divide(e){return this.x/=e.x,this.y/=e.y,this}divideScalar(e){return this.multiplyScalar(1/e)}applyMatrix3(e){const n=this.x,i=this.y,r=e.elements;return this.x=r[0]*n+r[3]*i+r[6],this.y=r[1]*n+r[4]*i+r[7],this}min(e){return this.x=Math.min(this.x,e.x),this.y=Math.min(this.y,e.y),this}max(e){return this.x=Math.max(this.x,e.x),this.y=Math.max(this.y,e.y),this}clamp(e,n){return this.x=Math.max(e.x,Math.min(n.x,this.x)),this.y=Math.max(e.y,Math.min(n.y,this.y)),this}clampScalar(e,n){return this.x=Math.max(e,Math.min(n,this.x)),this.y=Math.max(e,Math.min(n,this.y)),this}clampLength(e,n){const i=this.length();return this.divideScalar(i||1).multiplyScalar(Math.max(e,Math.min(n,i)))}floor(){return this.x=Math.floor(this.x),this.y=Math.floor(this.y),this}ceil(){return this.x=Math.ceil(this.x),this.y=Math.ceil(this.y),this}round(){return this.x=Math.round(this.x),this.y=Math.round(this.y),this}roundToZero(){return this.x=Math.trunc(this.x),this.y=Math.trunc(this.y),this}negate(){return this.x=-this.x,this.y=-this.y,this}dot(e){return this.x*e.x+this.y*e.y}cross(e){return this.x*e.y-this.y*e.x}lengthSq(){return this.x*this.x+this.y*this.y}length(){return Math.sqrt(this.x*this.x+this.y*this.y)}manhattanLength(){return Math.abs(this.x)+Math.abs(this.y)}normalize(){return this.divideScalar(this.length()||1)}angle(){return Math.atan2(-this.y,-this.x)+Math.PI}angleTo(e){const n=Math.sqrt(this.lengthSq()*e.lengthSq());if(n===0)return Math.PI/2;const i=this.dot(e)/n;return Math.acos(Zt(i,-1,1))}distanceTo(e){return Math.sqrt(this.distanceToSquared(e))}distanceToSquared(e){const n=this.x-e.x,i=this.y-e.y;return n*n+i*i}manhattanDistanceTo(e){return Math.abs(this.x-e.x)+Math.abs(this.y-e.y)}setLength(e){return this.normalize().multiplyScalar(e)}lerp(e,n){return this.x+=(e.x-this.x)*n,this.y+=(e.y-this.y)*n,this}lerpVectors(e,n,i){return this.x=e.x+(n.x-e.x)*i,this.y=e.y+(n.y-e.y)*i,this}equals(e){return e.x===this.x&&e.y===this.y}fromArray(e,n=0){return this.x=e[n],this.y=e[n+1],this}toArray(e=[],n=0){return e[n]=this.x,e[n+1]=this.y,e}fromBufferAttribute(e,n){return this.x=e.getX(n),this.y=e.getY(n),this}rotateAround(e,n){const i=Math.cos(n),r=Math.sin(n),s=this.x-e.x,o=this.y-e.y;return this.x=s*i-o*r+e.x,this.y=s*r+o*i+e.y,this}random(){return this.x=Math.random(),this.y=Math.random(),this}*[Symbol.iterator](){yield this.x,yield this.y}}class Ye{constructor(e,n,i,r,s,o,a,l,c){Ye.prototype.isMatrix3=!0,this.elements=[1,0,0,0,1,0,0,0,1],e!==void 0&&this.set(e,n,i,r,s,o,a,l,c)}set(e,n,i,r,s,o,a,l,c){const f=this.elements;return f[0]=e,f[1]=r,f[2]=a,f[3]=n,f[4]=s,f[5]=l,f[6]=i,f[7]=o,f[8]=c,this}identity(){return this.set(1,0,0,0,1,0,0,0,1),this}copy(e){const n=this.elements,i=e.elements;return n[0]=i[0],n[1]=i[1],n[2]=i[2],n[3]=i[3],n[4]=i[4],n[5]=i[5],n[6]=i[6],n[7]=i[7],n[8]=i[8],this}extractBasis(e,n,i){return e.setFromMatrix3Column(this,0),n.setFromMatrix3Column(this,1),i.setFromMatrix3Column(this,2),this}setFromMatrix4(e){const n=e.elements;return this.set(n[0],n[4],n[8],n[1],n[5],n[9],n[2],n[6],n[10]),this}multiply(e){return this.multiplyMatrices(this,e)}premultiply(e){return this.multiplyMatrices(e,this)}multiplyMatrices(e,n){const i=e.elements,r=n.elements,s=this.elements,o=i[0],a=i[3],l=i[6],c=i[1],f=i[4],h=i[7],u=i[2],p=i[5],v=i[8],g=r[0],m=r[3],d=r[6],x=r[1],_=r[4],S=r[7],A=r[2],E=r[5],y=r[8];return s[0]=o*g+a*x+l*A,s[3]=o*m+a*_+l*E,s[6]=o*d+a*S+l*y,s[1]=c*g+f*x+h*A,s[4]=c*m+f*_+h*E,s[7]=c*d+f*S+h*y,s[2]=u*g+p*x+v*A,s[5]=u*m+p*_+v*E,s[8]=u*d+p*S+v*y,this}multiplyScalar(e){const n=this.elements;return n[0]*=e,n[3]*=e,n[6]*=e,n[1]*=e,n[4]*=e,n[7]*=e,n[2]*=e,n[5]*=e,n[8]*=e,this}determinant(){const e=this.elements,n=e[0],i=e[1],r=e[2],s=e[3],o=e[4],a=e[5],l=e[6],c=e[7],f=e[8];return n*o*f-n*a*c-i*s*f+i*a*l+r*s*c-r*o*l}invert(){const e=this.elements,n=e[0],i=e[1],r=e[2],s=e[3],o=e[4],a=e[5],l=e[6],c=e[7],f=e[8],h=f*o-a*c,u=a*l-f*s,p=c*s-o*l,v=n*h+i*u+r*p;if(v===0)return this.set(0,0,0,0,0,0,0,0,0);const g=1/v;return e[0]=h*g,e[1]=(r*c-f*i)*g,e[2]=(a*i-r*o)*g,e[3]=u*g,e[4]=(f*n-r*l)*g,e[5]=(r*s-a*n)*g,e[6]=p*g,e[7]=(i*l-c*n)*g,e[8]=(o*n-i*s)*g,this}transpose(){let e;const n=this.elements;return e=n[1],n[1]=n[3],n[3]=e,e=n[2],n[2]=n[6],n[6]=e,e=n[5],n[5]=n[7],n[7]=e,this}getNormalMatrix(e){return this.setFromMatrix4(e).invert().transpose()}transposeIntoArray(e){const n=this.elements;return e[0]=n[0],e[1]=n[3],e[2]=n[6],e[3]=n[1],e[4]=n[4],e[5]=n[7],e[6]=n[2],e[7]=n[5],e[8]=n[8],this}setUvTransform(e,n,i,r,s,o,a){const l=Math.cos(s),c=Math.sin(s);return this.set(i*l,i*c,-i*(l*o+c*a)+o+e,-r*c,r*l,-r*(-c*o+l*a)+a+n,0,0,1),this}scale(e,n){return this.premultiply(Yf.makeScale(e,n)),this}rotate(e){return this.premultiply(Yf.makeRotation(-e)),this}translate(e,n){return this.premultiply(Yf.makeTranslation(e,n)),this}makeTranslation(e,n){return e.isVector2?this.set(1,0,e.x,0,1,e.y,0,0,1):this.set(1,0,e,0,1,n,0,0,1),this}makeRotation(e){const n=Math.cos(e),i=Math.sin(e);return this.set(n,-i,0,i,n,0,0,0,1),this}makeScale(e,n){return this.set(e,0,0,0,n,0,0,0,1),this}equals(e){const n=this.elements,i=e.elements;for(let r=0;r<9;r++)if(n[r]!==i[r])return!1;return!0}fromArray(e,n=0){for(let i=0;i<9;i++)this.elements[i]=e[i+n];return this}toArray(e=[],n=0){const i=this.elements;return e[n]=i[0],e[n+1]=i[1],e[n+2]=i[2],e[n+3]=i[3],e[n+4]=i[4],e[n+5]=i[5],e[n+6]=i[6],e[n+7]=i[7],e[n+8]=i[8],e}clone(){return new this.constructor().fromArray(this.elements)}}const Yf=new Ye;function sE(t){for(let e=t.length-1;e>=0;--e)if(t[e]>=65535)return!0;return!1}function fu(t){return document.createElementNS("http://www.w3.org/1999/xhtml",t)}function GR(){const t=fu("canvas");return t.style.display="block",t}const qv={};function Aa(t){t in qv||(qv[t]=!0,console.warn(t))}const Kv=new Ye().set(.8224621,.177538,0,.0331941,.9668058,0,.0170827,.0723974,.9105199),Zv=new Ye().set(1.2249401,-.2249404,0,-.0420569,1.0420571,0,-.0196376,-.0786361,1.0982735),Fl={[Bi]:{transfer:au,primaries:lu,toReference:t=>t,fromReference:t=>t},[Nt]:{transfer:ct,primaries:lu,toReference:t=>t.convertSRGBToLinear(),fromReference:t=>t.convertLinearToSRGB()},[Hu]:{transfer:au,primaries:cu,toReference:t=>t.applyMatrix3(Zv),fromReference:t=>t.applyMatrix3(Kv)},[rm]:{transfer:ct,primaries:cu,toReference:t=>t.convertSRGBToLinear().applyMatrix3(Zv),fromReference:t=>t.applyMatrix3(Kv).convertLinearToSRGB()}},VR=new Set([Bi,Hu]),st={enabled:!0,_workingColorSpace:Bi,get workingColorSpace(){return this._workingColorSpace},set workingColorSpace(t){if(!VR.has(t))throw new Error(`Unsupported working color space, "${t}".`);this._workingColorSpace=t},convert:function(t,e,n){if(this.enabled===!1||e===n||!e||!n)return t;const i=Fl[e].toReference,r=Fl[n].fromReference;return r(i(t))},fromWorkingColorSpace:function(t,e){return this.convert(t,this._workingColorSpace,e)},toWorkingColorSpace:function(t,e){return this.convert(t,e,this._workingColorSpace)},getPrimaries:function(t){return Fl[t].primaries},getTransfer:function(t){return t===Dn?au:Fl[t].transfer}};function Eo(t){return t<.04045?t*.0773993808:Math.pow(t*.9478672986+.0521327014,2.4)}function qf(t){return t<.0031308?t*12.92:1.055*Math.pow(t,.41666)-.055}let Ns;class oE{static getDataURL(e){if(/^data:/i.test(e.src)||typeof HTMLCanvasElement>"u")return e.src;let n;if(e instanceof HTMLCanvasElement)n=e;else{Ns===void 0&&(Ns=fu("canvas")),Ns.width=e.width,Ns.height=e.height;const i=Ns.getContext("2d");e instanceof ImageData?i.putImageData(e,0,0):i.drawImage(e,0,0,e.width,e.height),n=Ns}return n.width>2048||n.height>2048?(console.warn("THREE.ImageUtils.getDataURL: Image converted to jpg for performance reasons",e),n.toDataURL("image/jpeg",.6)):n.toDataURL("image/png")}static sRGBToLinear(e){if(typeof HTMLImageElement<"u"&&e instanceof HTMLImageElement||typeof HTMLCanvasElement<"u"&&e instanceof HTMLCanvasElement||typeof ImageBitmap<"u"&&e instanceof ImageBitmap){const n=fu("canvas");n.width=e.width,n.height=e.height;const i=n.getContext("2d");i.drawImage(e,0,0,e.width,e.height);const r=i.getImageData(0,0,e.width,e.height),s=r.data;for(let o=0;o<s.length;o++)s[o]=Eo(s[o]/255)*255;return i.putImageData(r,0,0),n}else if(e.data){const n=e.data.slice(0);for(let i=0;i<n.length;i++)n instanceof Uint8Array||n instanceof Uint8ClampedArray?n[i]=Math.floor(Eo(n[i]/255)*255):n[i]=Eo(n[i]);return{data:n,width:e.width,height:e.height}}else return console.warn("THREE.ImageUtils.sRGBToLinear(): Unsupported image type. No color space conversion applied."),e}}let WR=0;class aE{constructor(e=null){this.isSource=!0,Object.defineProperty(this,"id",{value:WR++}),this.uuid=sl(),this.data=e,this.version=0}set needsUpdate(e){e===!0&&this.version++}toJSON(e){const n=e===void 0||typeof e=="string";if(!n&&e.images[this.uuid]!==void 0)return e.images[this.uuid];const i={uuid:this.uuid,url:""},r=this.data;if(r!==null){let s;if(Array.isArray(r)){s=[];for(let o=0,a=r.length;o<a;o++)r[o].isDataTexture?s.push(Kf(r[o].image)):s.push(Kf(r[o]))}else s=Kf(r);i.url=s}return n||(e.images[this.uuid]=i),i}}function Kf(t){return typeof HTMLImageElement<"u"&&t instanceof HTMLImageElement||typeof HTMLCanvasElement<"u"&&t instanceof HTMLCanvasElement||typeof ImageBitmap<"u"&&t instanceof ImageBitmap?oE.getDataURL(t):t.data?{data:Array.from(t.data),width:t.width,height:t.height,type:t.data.constructor.name}:(console.warn("THREE.Texture: Unable to serialize Texture."),{})}let jR=0;class Sn extends Es{constructor(e=Sn.DEFAULT_IMAGE,n=Sn.DEFAULT_MAPPING,i=Xn,r=Xn,s=Ln,o=qa,a=$n,l=Er,c=Sn.DEFAULT_ANISOTROPY,f=Dn){super(),this.isTexture=!0,Object.defineProperty(this,"id",{value:jR++}),this.uuid=sl(),this.name="",this.source=new aE(e),this.mipmaps=[],this.mapping=n,this.channel=0,this.wrapS=i,this.wrapT=r,this.magFilter=s,this.minFilter=o,this.anisotropy=c,this.format=a,this.internalFormat=null,this.type=l,this.offset=new ze(0,0),this.repeat=new ze(1,1),this.center=new ze(0,0),this.rotation=0,this.matrixAutoUpdate=!0,this.matrix=new Ye,this.generateMipmaps=!0,this.premultiplyAlpha=!1,this.flipY=!0,this.unpackAlignment=4,typeof f=="string"?this.colorSpace=f:(Aa("THREE.Texture: Property .encoding has been replaced by .colorSpace."),this.colorSpace=f===ls?Nt:Dn),this.userData={},this.version=0,this.onUpdate=null,this.isRenderTargetTexture=!1,this.needsPMREMUpdate=!1}get image(){return this.source.data}set image(e=null){this.source.data=e}updateMatrix(){this.matrix.setUvTransform(this.offset.x,this.offset.y,this.repeat.x,this.repeat.y,this.rotation,this.center.x,this.center.y)}clone(){return new this.constructor().copy(this)}copy(e){return this.name=e.name,this.source=e.source,this.mipmaps=e.mipmaps.slice(0),this.mapping=e.mapping,this.channel=e.channel,this.wrapS=e.wrapS,this.wrapT=e.wrapT,this.magFilter=e.magFilter,this.minFilter=e.minFilter,this.anisotropy=e.anisotropy,this.format=e.format,this.internalFormat=e.internalFormat,this.type=e.type,this.offset.copy(e.offset),this.repeat.copy(e.repeat),this.center.copy(e.center),this.rotation=e.rotation,this.matrixAutoUpdate=e.matrixAutoUpdate,this.matrix.copy(e.matrix),this.generateMipmaps=e.generateMipmaps,this.premultiplyAlpha=e.premultiplyAlpha,this.flipY=e.flipY,this.unpackAlignment=e.unpackAlignment,this.colorSpace=e.colorSpace,this.userData=JSON.parse(JSON.stringify(e.userData)),this.needsUpdate=!0,this}toJSON(e){const n=e===void 0||typeof e=="string";if(!n&&e.textures[this.uuid]!==void 0)return e.textures[this.uuid];const i={metadata:{version:4.6,type:"Texture",generator:"Texture.toJSON"},uuid:this.uuid,name:this.name,image:this.source.toJSON(e).uuid,mapping:this.mapping,channel:this.channel,repeat:[this.repeat.x,this.repeat.y],offset:[this.offset.x,this.offset.y],center:[this.center.x,this.center.y],rotation:this.rotation,wrap:[this.wrapS,this.wrapT],format:this.format,internalFormat:this.internalFormat,type:this.type,colorSpace:this.colorSpace,minFilter:this.minFilter,magFilter:this.magFilter,anisotropy:this.anisotropy,flipY:this.flipY,generateMipmaps:this.generateMipmaps,premultiplyAlpha:this.premultiplyAlpha,unpackAlignment:this.unpackAlignment};return Object.keys(this.userData).length>0&&(i.userData=this.userData),n||(e.textures[this.uuid]=i),i}dispose(){this.dispatchEvent({type:"dispose"})}transformUv(e){if(this.mapping!==YS)return e;if(e.applyMatrix3(this.matrix),e.x<0||e.x>1)switch(this.wrapS){case Rh:e.x=e.x-Math.floor(e.x);break;case Xn:e.x=e.x<0?0:1;break;case Ph:Math.abs(Math.floor(e.x)%2)===1?e.x=Math.ceil(e.x)-e.x:e.x=e.x-Math.floor(e.x);break}if(e.y<0||e.y>1)switch(this.wrapT){case Rh:e.y=e.y-Math.floor(e.y);break;case Xn:e.y=e.y<0?0:1;break;case Ph:Math.abs(Math.floor(e.y)%2)===1?e.y=Math.ceil(e.y)-e.y:e.y=e.y-Math.floor(e.y);break}return this.flipY&&(e.y=1-e.y),e}set needsUpdate(e){e===!0&&(this.version++,this.source.needsUpdate=!0)}get encoding(){return Aa("THREE.Texture: Property .encoding has been replaced by .colorSpace."),this.colorSpace===Nt?ls:nE}set encoding(e){Aa("THREE.Texture: Property .encoding has been replaced by .colorSpace."),this.colorSpace=e===ls?Nt:Dn}}Sn.DEFAULT_IMAGE=null;Sn.DEFAULT_MAPPING=YS;Sn.DEFAULT_ANISOTROPY=1;class Dt{constructor(e=0,n=0,i=0,r=1){Dt.prototype.isVector4=!0,this.x=e,this.y=n,this.z=i,this.w=r}get width(){return this.z}set width(e){this.z=e}get height(){return this.w}set height(e){this.w=e}set(e,n,i,r){return this.x=e,this.y=n,this.z=i,this.w=r,this}setScalar(e){return this.x=e,this.y=e,this.z=e,this.w=e,this}setX(e){return this.x=e,this}setY(e){return this.y=e,this}setZ(e){return this.z=e,this}setW(e){return this.w=e,this}setComponent(e,n){switch(e){case 0:this.x=n;break;case 1:this.y=n;break;case 2:this.z=n;break;case 3:this.w=n;break;default:throw new Error("index is out of range: "+e)}return this}getComponent(e){switch(e){case 0:return this.x;case 1:return this.y;case 2:return this.z;case 3:return this.w;default:throw new Error("index is out of range: "+e)}}clone(){return new this.constructor(this.x,this.y,this.z,this.w)}copy(e){return this.x=e.x,this.y=e.y,this.z=e.z,this.w=e.w!==void 0?e.w:1,this}add(e){return this.x+=e.x,this.y+=e.y,this.z+=e.z,this.w+=e.w,this}addScalar(e){return this.x+=e,this.y+=e,this.z+=e,this.w+=e,this}addVectors(e,n){return this.x=e.x+n.x,this.y=e.y+n.y,this.z=e.z+n.z,this.w=e.w+n.w,this}addScaledVector(e,n){return this.x+=e.x*n,this.y+=e.y*n,this.z+=e.z*n,this.w+=e.w*n,this}sub(e){return this.x-=e.x,this.y-=e.y,this.z-=e.z,this.w-=e.w,this}subScalar(e){return this.x-=e,this.y-=e,this.z-=e,this.w-=e,this}subVectors(e,n){return this.x=e.x-n.x,this.y=e.y-n.y,this.z=e.z-n.z,this.w=e.w-n.w,this}multiply(e){return this.x*=e.x,this.y*=e.y,this.z*=e.z,this.w*=e.w,this}multiplyScalar(e){return this.x*=e,this.y*=e,this.z*=e,this.w*=e,this}applyMatrix4(e){const n=this.x,i=this.y,r=this.z,s=this.w,o=e.elements;return this.x=o[0]*n+o[4]*i+o[8]*r+o[12]*s,this.y=o[1]*n+o[5]*i+o[9]*r+o[13]*s,this.z=o[2]*n+o[6]*i+o[10]*r+o[14]*s,this.w=o[3]*n+o[7]*i+o[11]*r+o[15]*s,this}divideScalar(e){return this.multiplyScalar(1/e)}setAxisAngleFromQuaternion(e){this.w=2*Math.acos(e.w);const n=Math.sqrt(1-e.w*e.w);return n<1e-4?(this.x=1,this.y=0,this.z=0):(this.x=e.x/n,this.y=e.y/n,this.z=e.z/n),this}setAxisAngleFromRotationMatrix(e){let n,i,r,s;const l=e.elements,c=l[0],f=l[4],h=l[8],u=l[1],p=l[5],v=l[9],g=l[2],m=l[6],d=l[10];if(Math.abs(f-u)<.01&&Math.abs(h-g)<.01&&Math.abs(v-m)<.01){if(Math.abs(f+u)<.1&&Math.abs(h+g)<.1&&Math.abs(v+m)<.1&&Math.abs(c+p+d-3)<.1)return this.set(1,0,0,0),this;n=Math.PI;const _=(c+1)/2,S=(p+1)/2,A=(d+1)/2,E=(f+u)/4,y=(h+g)/4,D=(v+m)/4;return _>S&&_>A?_<.01?(i=0,r=.707106781,s=.707106781):(i=Math.sqrt(_),r=E/i,s=y/i):S>A?S<.01?(i=.707106781,r=0,s=.707106781):(r=Math.sqrt(S),i=E/r,s=D/r):A<.01?(i=.707106781,r=.707106781,s=0):(s=Math.sqrt(A),i=y/s,r=D/s),this.set(i,r,s,n),this}let x=Math.sqrt((m-v)*(m-v)+(h-g)*(h-g)+(u-f)*(u-f));return Math.abs(x)<.001&&(x=1),this.x=(m-v)/x,this.y=(h-g)/x,this.z=(u-f)/x,this.w=Math.acos((c+p+d-1)/2),this}min(e){return this.x=Math.min(this.x,e.x),this.y=Math.min(this.y,e.y),this.z=Math.min(this.z,e.z),this.w=Math.min(this.w,e.w),this}max(e){return this.x=Math.max(this.x,e.x),this.y=Math.max(this.y,e.y),this.z=Math.max(this.z,e.z),this.w=Math.max(this.w,e.w),this}clamp(e,n){return this.x=Math.max(e.x,Math.min(n.x,this.x)),this.y=Math.max(e.y,Math.min(n.y,this.y)),this.z=Math.max(e.z,Math.min(n.z,this.z)),this.w=Math.max(e.w,Math.min(n.w,this.w)),this}clampScalar(e,n){return this.x=Math.max(e,Math.min(n,this.x)),this.y=Math.max(e,Math.min(n,this.y)),this.z=Math.max(e,Math.min(n,this.z)),this.w=Math.max(e,Math.min(n,this.w)),this}clampLength(e,n){const i=this.length();return this.divideScalar(i||1).multiplyScalar(Math.max(e,Math.min(n,i)))}floor(){return this.x=Math.floor(this.x),this.y=Math.floor(this.y),this.z=Math.floor(this.z),this.w=Math.floor(this.w),this}ceil(){return this.x=Math.ceil(this.x),this.y=Math.ceil(this.y),this.z=Math.ceil(this.z),this.w=Math.ceil(this.w),this}round(){return this.x=Math.round(this.x),this.y=Math.round(this.y),this.z=Math.round(this.z),this.w=Math.round(this.w),this}roundToZero(){return this.x=Math.trunc(this.x),this.y=Math.trunc(this.y),this.z=Math.trunc(this.z),this.w=Math.trunc(this.w),this}negate(){return this.x=-this.x,this.y=-this.y,this.z=-this.z,this.w=-this.w,this}dot(e){return this.x*e.x+this.y*e.y+this.z*e.z+this.w*e.w}lengthSq(){return this.x*this.x+this.y*this.y+this.z*this.z+this.w*this.w}length(){return Math.sqrt(this.x*this.x+this.y*this.y+this.z*this.z+this.w*this.w)}manhattanLength(){return Math.abs(this.x)+Math.abs(this.y)+Math.abs(this.z)+Math.abs(this.w)}normalize(){return this.divideScalar(this.length()||1)}setLength(e){return this.normalize().multiplyScalar(e)}lerp(e,n){return this.x+=(e.x-this.x)*n,this.y+=(e.y-this.y)*n,this.z+=(e.z-this.z)*n,this.w+=(e.w-this.w)*n,this}lerpVectors(e,n,i){return this.x=e.x+(n.x-e.x)*i,this.y=e.y+(n.y-e.y)*i,this.z=e.z+(n.z-e.z)*i,this.w=e.w+(n.w-e.w)*i,this}equals(e){return e.x===this.x&&e.y===this.y&&e.z===this.z&&e.w===this.w}fromArray(e,n=0){return this.x=e[n],this.y=e[n+1],this.z=e[n+2],this.w=e[n+3],this}toArray(e=[],n=0){return e[n]=this.x,e[n+1]=this.y,e[n+2]=this.z,e[n+3]=this.w,e}fromBufferAttribute(e,n){return this.x=e.getX(n),this.y=e.getY(n),this.z=e.getZ(n),this.w=e.getW(n),this}random(){return this.x=Math.random(),this.y=Math.random(),this.z=Math.random(),this.w=Math.random(),this}*[Symbol.iterator](){yield this.x,yield this.y,yield this.z,yield this.w}}class XR extends Es{constructor(e=1,n=1,i={}){super(),this.isRenderTarget=!0,this.width=e,this.height=n,this.depth=1,this.scissor=new Dt(0,0,e,n),this.scissorTest=!1,this.viewport=new Dt(0,0,e,n);const r={width:e,height:n,depth:1};i.encoding!==void 0&&(Aa("THREE.WebGLRenderTarget: option.encoding has been replaced by option.colorSpace."),i.colorSpace=i.encoding===ls?Nt:Dn),i=Object.assign({generateMipmaps:!1,internalFormat:null,minFilter:Ln,depthBuffer:!0,stencilBuffer:!1,depthTexture:null,samples:0},i),this.texture=new Sn(r,i.mapping,i.wrapS,i.wrapT,i.magFilter,i.minFilter,i.format,i.type,i.anisotropy,i.colorSpace),this.texture.isRenderTargetTexture=!0,this.texture.flipY=!1,this.texture.generateMipmaps=i.generateMipmaps,this.texture.internalFormat=i.internalFormat,this.depthBuffer=i.depthBuffer,this.stencilBuffer=i.stencilBuffer,this.depthTexture=i.depthTexture,this.samples=i.samples}setSize(e,n,i=1){(this.width!==e||this.height!==n||this.depth!==i)&&(this.width=e,this.height=n,this.depth=i,this.texture.image.width=e,this.texture.image.height=n,this.texture.image.depth=i,this.dispose()),this.viewport.set(0,0,e,n),this.scissor.set(0,0,e,n)}clone(){return new this.constructor().copy(this)}copy(e){this.width=e.width,this.height=e.height,this.depth=e.depth,this.scissor.copy(e.scissor),this.scissorTest=e.scissorTest,this.viewport.copy(e.viewport),this.texture=e.texture.clone(),this.texture.isRenderTargetTexture=!0;const n=Object.assign({},e.texture.image);return this.texture.source=new aE(n),this.depthBuffer=e.depthBuffer,this.stencilBuffer=e.stencilBuffer,e.depthTexture!==null&&(this.depthTexture=e.depthTexture.clone()),this.samples=e.samples,this}dispose(){this.dispatchEvent({type:"dispose"})}}class _s extends XR{constructor(e=1,n=1,i={}){super(e,n,i),this.isWebGLRenderTarget=!0}}class lE extends Sn{constructor(e=null,n=1,i=1,r=1){super(null),this.isDataArrayTexture=!0,this.image={data:e,width:n,height:i,depth:r},this.magFilter=Kt,this.minFilter=Kt,this.wrapR=Xn,this.generateMipmaps=!1,this.flipY=!1,this.unpackAlignment=1}}class $R extends Sn{constructor(e=null,n=1,i=1,r=1){super(null),this.isData3DTexture=!0,this.image={data:e,width:n,height:i,depth:r},this.magFilter=Kt,this.minFilter=Kt,this.wrapR=Xn,this.generateMipmaps=!1,this.flipY=!1,this.unpackAlignment=1}}class Rr{constructor(e=0,n=0,i=0,r=1){this.isQuaternion=!0,this._x=e,this._y=n,this._z=i,this._w=r}static slerpFlat(e,n,i,r,s,o,a){let l=i[r+0],c=i[r+1],f=i[r+2],h=i[r+3];const u=s[o+0],p=s[o+1],v=s[o+2],g=s[o+3];if(a===0){e[n+0]=l,e[n+1]=c,e[n+2]=f,e[n+3]=h;return}if(a===1){e[n+0]=u,e[n+1]=p,e[n+2]=v,e[n+3]=g;return}if(h!==g||l!==u||c!==p||f!==v){let m=1-a;const d=l*u+c*p+f*v+h*g,x=d>=0?1:-1,_=1-d*d;if(_>Number.EPSILON){const A=Math.sqrt(_),E=Math.atan2(A,d*x);m=Math.sin(m*E)/A,a=Math.sin(a*E)/A}const S=a*x;if(l=l*m+u*S,c=c*m+p*S,f=f*m+v*S,h=h*m+g*S,m===1-a){const A=1/Math.sqrt(l*l+c*c+f*f+h*h);l*=A,c*=A,f*=A,h*=A}}e[n]=l,e[n+1]=c,e[n+2]=f,e[n+3]=h}static multiplyQuaternionsFlat(e,n,i,r,s,o){const a=i[r],l=i[r+1],c=i[r+2],f=i[r+3],h=s[o],u=s[o+1],p=s[o+2],v=s[o+3];return e[n]=a*v+f*h+l*p-c*u,e[n+1]=l*v+f*u+c*h-a*p,e[n+2]=c*v+f*p+a*u-l*h,e[n+3]=f*v-a*h-l*u-c*p,e}get x(){return this._x}set x(e){this._x=e,this._onChangeCallback()}get y(){return this._y}set y(e){this._y=e,this._onChangeCallback()}get z(){return this._z}set z(e){this._z=e,this._onChangeCallback()}get w(){return this._w}set w(e){this._w=e,this._onChangeCallback()}set(e,n,i,r){return this._x=e,this._y=n,this._z=i,this._w=r,this._onChangeCallback(),this}clone(){return new this.constructor(this._x,this._y,this._z,this._w)}copy(e){return this._x=e.x,this._y=e.y,this._z=e.z,this._w=e.w,this._onChangeCallback(),this}setFromEuler(e,n=!0){const i=e._x,r=e._y,s=e._z,o=e._order,a=Math.cos,l=Math.sin,c=a(i/2),f=a(r/2),h=a(s/2),u=l(i/2),p=l(r/2),v=l(s/2);switch(o){case"XYZ":this._x=u*f*h+c*p*v,this._y=c*p*h-u*f*v,this._z=c*f*v+u*p*h,this._w=c*f*h-u*p*v;break;case"YXZ":this._x=u*f*h+c*p*v,this._y=c*p*h-u*f*v,this._z=c*f*v-u*p*h,this._w=c*f*h+u*p*v;break;case"ZXY":this._x=u*f*h-c*p*v,this._y=c*p*h+u*f*v,this._z=c*f*v+u*p*h,this._w=c*f*h-u*p*v;break;case"ZYX":this._x=u*f*h-c*p*v,this._y=c*p*h+u*f*v,this._z=c*f*v-u*p*h,this._w=c*f*h+u*p*v;break;case"YZX":this._x=u*f*h+c*p*v,this._y=c*p*h+u*f*v,this._z=c*f*v-u*p*h,this._w=c*f*h-u*p*v;break;case"XZY":this._x=u*f*h-c*p*v,this._y=c*p*h-u*f*v,this._z=c*f*v+u*p*h,this._w=c*f*h+u*p*v;break;default:console.warn("THREE.Quaternion: .setFromEuler() encountered an unknown order: "+o)}return n===!0&&this._onChangeCallback(),this}setFromAxisAngle(e,n){const i=n/2,r=Math.sin(i);return this._x=e.x*r,this._y=e.y*r,this._z=e.z*r,this._w=Math.cos(i),this._onChangeCallback(),this}setFromRotationMatrix(e){const n=e.elements,i=n[0],r=n[4],s=n[8],o=n[1],a=n[5],l=n[9],c=n[2],f=n[6],h=n[10],u=i+a+h;if(u>0){const p=.5/Math.sqrt(u+1);this._w=.25/p,this._x=(f-l)*p,this._y=(s-c)*p,this._z=(o-r)*p}else if(i>a&&i>h){const p=2*Math.sqrt(1+i-a-h);this._w=(f-l)/p,this._x=.25*p,this._y=(r+o)/p,this._z=(s+c)/p}else if(a>h){const p=2*Math.sqrt(1+a-i-h);this._w=(s-c)/p,this._x=(r+o)/p,this._y=.25*p,this._z=(l+f)/p}else{const p=2*Math.sqrt(1+h-i-a);this._w=(o-r)/p,this._x=(s+c)/p,this._y=(l+f)/p,this._z=.25*p}return this._onChangeCallback(),this}setFromUnitVectors(e,n){let i=e.dot(n)+1;return i<Number.EPSILON?(i=0,Math.abs(e.x)>Math.abs(e.z)?(this._x=-e.y,this._y=e.x,this._z=0,this._w=i):(this._x=0,this._y=-e.z,this._z=e.y,this._w=i)):(this._x=e.y*n.z-e.z*n.y,this._y=e.z*n.x-e.x*n.z,this._z=e.x*n.y-e.y*n.x,this._w=i),this.normalize()}angleTo(e){return 2*Math.acos(Math.abs(Zt(this.dot(e),-1,1)))}rotateTowards(e,n){const i=this.angleTo(e);if(i===0)return this;const r=Math.min(1,n/i);return this.slerp(e,r),this}identity(){return this.set(0,0,0,1)}invert(){return this.conjugate()}conjugate(){return this._x*=-1,this._y*=-1,this._z*=-1,this._onChangeCallback(),this}dot(e){return this._x*e._x+this._y*e._y+this._z*e._z+this._w*e._w}lengthSq(){return this._x*this._x+this._y*this._y+this._z*this._z+this._w*this._w}length(){return Math.sqrt(this._x*this._x+this._y*this._y+this._z*this._z+this._w*this._w)}normalize(){let e=this.length();return e===0?(this._x=0,this._y=0,this._z=0,this._w=1):(e=1/e,this._x=this._x*e,this._y=this._y*e,this._z=this._z*e,this._w=this._w*e),this._onChangeCallback(),this}multiply(e){return this.multiplyQuaternions(this,e)}premultiply(e){return this.multiplyQuaternions(e,this)}multiplyQuaternions(e,n){const i=e._x,r=e._y,s=e._z,o=e._w,a=n._x,l=n._y,c=n._z,f=n._w;return this._x=i*f+o*a+r*c-s*l,this._y=r*f+o*l+s*a-i*c,this._z=s*f+o*c+i*l-r*a,this._w=o*f-i*a-r*l-s*c,this._onChangeCallback(),this}slerp(e,n){if(n===0)return this;if(n===1)return this.copy(e);const i=this._x,r=this._y,s=this._z,o=this._w;let a=o*e._w+i*e._x+r*e._y+s*e._z;if(a<0?(this._w=-e._w,this._x=-e._x,this._y=-e._y,this._z=-e._z,a=-a):this.copy(e),a>=1)return this._w=o,this._x=i,this._y=r,this._z=s,this;const l=1-a*a;if(l<=Number.EPSILON){const p=1-n;return this._w=p*o+n*this._w,this._x=p*i+n*this._x,this._y=p*r+n*this._y,this._z=p*s+n*this._z,this.normalize(),this}const c=Math.sqrt(l),f=Math.atan2(c,a),h=Math.sin((1-n)*f)/c,u=Math.sin(n*f)/c;return this._w=o*h+this._w*u,this._x=i*h+this._x*u,this._y=r*h+this._y*u,this._z=s*h+this._z*u,this._onChangeCallback(),this}slerpQuaternions(e,n,i){return this.copy(e).slerp(n,i)}random(){const e=Math.random(),n=Math.sqrt(1-e),i=Math.sqrt(e),r=2*Math.PI*Math.random(),s=2*Math.PI*Math.random();return this.set(n*Math.cos(r),i*Math.sin(s),i*Math.cos(s),n*Math.sin(r))}equals(e){return e._x===this._x&&e._y===this._y&&e._z===this._z&&e._w===this._w}fromArray(e,n=0){return this._x=e[n],this._y=e[n+1],this._z=e[n+2],this._w=e[n+3],this._onChangeCallback(),this}toArray(e=[],n=0){return e[n]=this._x,e[n+1]=this._y,e[n+2]=this._z,e[n+3]=this._w,e}fromBufferAttribute(e,n){return this._x=e.getX(n),this._y=e.getY(n),this._z=e.getZ(n),this._w=e.getW(n),this._onChangeCallback(),this}toJSON(){return this.toArray()}_onChange(e){return this._onChangeCallback=e,this}_onChangeCallback(){}*[Symbol.iterator](){yield this._x,yield this._y,yield this._z,yield this._w}}class B{constructor(e=0,n=0,i=0){B.prototype.isVector3=!0,this.x=e,this.y=n,this.z=i}set(e,n,i){return i===void 0&&(i=this.z),this.x=e,this.y=n,this.z=i,this}setScalar(e){return this.x=e,this.y=e,this.z=e,this}setX(e){return this.x=e,this}setY(e){return this.y=e,this}setZ(e){return this.z=e,this}setComponent(e,n){switch(e){case 0:this.x=n;break;case 1:this.y=n;break;case 2:this.z=n;break;default:throw new Error("index is out of range: "+e)}return this}getComponent(e){switch(e){case 0:return this.x;case 1:return this.y;case 2:return this.z;default:throw new Error("index is out of range: "+e)}}clone(){return new this.constructor(this.x,this.y,this.z)}copy(e){return this.x=e.x,this.y=e.y,this.z=e.z,this}add(e){return this.x+=e.x,this.y+=e.y,this.z+=e.z,this}addScalar(e){return this.x+=e,this.y+=e,this.z+=e,this}addVectors(e,n){return this.x=e.x+n.x,this.y=e.y+n.y,this.z=e.z+n.z,this}addScaledVector(e,n){return this.x+=e.x*n,this.y+=e.y*n,this.z+=e.z*n,this}sub(e){return this.x-=e.x,this.y-=e.y,this.z-=e.z,this}subScalar(e){return this.x-=e,this.y-=e,this.z-=e,this}subVectors(e,n){return this.x=e.x-n.x,this.y=e.y-n.y,this.z=e.z-n.z,this}multiply(e){return this.x*=e.x,this.y*=e.y,this.z*=e.z,this}multiplyScalar(e){return this.x*=e,this.y*=e,this.z*=e,this}multiplyVectors(e,n){return this.x=e.x*n.x,this.y=e.y*n.y,this.z=e.z*n.z,this}applyEuler(e){return this.applyQuaternion(Qv.setFromEuler(e))}applyAxisAngle(e,n){return this.applyQuaternion(Qv.setFromAxisAngle(e,n))}applyMatrix3(e){const n=this.x,i=this.y,r=this.z,s=e.elements;return this.x=s[0]*n+s[3]*i+s[6]*r,this.y=s[1]*n+s[4]*i+s[7]*r,this.z=s[2]*n+s[5]*i+s[8]*r,this}applyNormalMatrix(e){return this.applyMatrix3(e).normalize()}applyMatrix4(e){const n=this.x,i=this.y,r=this.z,s=e.elements,o=1/(s[3]*n+s[7]*i+s[11]*r+s[15]);return this.x=(s[0]*n+s[4]*i+s[8]*r+s[12])*o,this.y=(s[1]*n+s[5]*i+s[9]*r+s[13])*o,this.z=(s[2]*n+s[6]*i+s[10]*r+s[14])*o,this}applyQuaternion(e){const n=this.x,i=this.y,r=this.z,s=e.x,o=e.y,a=e.z,l=e.w,c=2*(o*r-a*i),f=2*(a*n-s*r),h=2*(s*i-o*n);return this.x=n+l*c+o*h-a*f,this.y=i+l*f+a*c-s*h,this.z=r+l*h+s*f-o*c,this}project(e){return this.applyMatrix4(e.matrixWorldInverse).applyMatrix4(e.projectionMatrix)}unproject(e){return this.applyMatrix4(e.projectionMatrixInverse).applyMatrix4(e.matrixWorld)}transformDirection(e){const n=this.x,i=this.y,r=this.z,s=e.elements;return this.x=s[0]*n+s[4]*i+s[8]*r,this.y=s[1]*n+s[5]*i+s[9]*r,this.z=s[2]*n+s[6]*i+s[10]*r,this.normalize()}divide(e){return this.x/=e.x,this.y/=e.y,this.z/=e.z,this}divideScalar(e){return this.multiplyScalar(1/e)}min(e){return this.x=Math.min(this.x,e.x),this.y=Math.min(this.y,e.y),this.z=Math.min(this.z,e.z),this}max(e){return this.x=Math.max(this.x,e.x),this.y=Math.max(this.y,e.y),this.z=Math.max(this.z,e.z),this}clamp(e,n){return this.x=Math.max(e.x,Math.min(n.x,this.x)),this.y=Math.max(e.y,Math.min(n.y,this.y)),this.z=Math.max(e.z,Math.min(n.z,this.z)),this}clampScalar(e,n){return this.x=Math.max(e,Math.min(n,this.x)),this.y=Math.max(e,Math.min(n,this.y)),this.z=Math.max(e,Math.min(n,this.z)),this}clampLength(e,n){const i=this.length();return this.divideScalar(i||1).multiplyScalar(Math.max(e,Math.min(n,i)))}floor(){return this.x=Math.floor(this.x),this.y=Math.floor(this.y),this.z=Math.floor(this.z),this}ceil(){return this.x=Math.ceil(this.x),this.y=Math.ceil(this.y),this.z=Math.ceil(this.z),this}round(){return this.x=Math.round(this.x),this.y=Math.round(this.y),this.z=Math.round(this.z),this}roundToZero(){return this.x=Math.trunc(this.x),this.y=Math.trunc(this.y),this.z=Math.trunc(this.z),this}negate(){return this.x=-this.x,this.y=-this.y,this.z=-this.z,this}dot(e){return this.x*e.x+this.y*e.y+this.z*e.z}lengthSq(){return this.x*this.x+this.y*this.y+this.z*this.z}length(){return Math.sqrt(this.x*this.x+this.y*this.y+this.z*this.z)}manhattanLength(){return Math.abs(this.x)+Math.abs(this.y)+Math.abs(this.z)}normalize(){return this.divideScalar(this.length()||1)}setLength(e){return this.normalize().multiplyScalar(e)}lerp(e,n){return this.x+=(e.x-this.x)*n,this.y+=(e.y-this.y)*n,this.z+=(e.z-this.z)*n,this}lerpVectors(e,n,i){return this.x=e.x+(n.x-e.x)*i,this.y=e.y+(n.y-e.y)*i,this.z=e.z+(n.z-e.z)*i,this}cross(e){return this.crossVectors(this,e)}crossVectors(e,n){const i=e.x,r=e.y,s=e.z,o=n.x,a=n.y,l=n.z;return this.x=r*l-s*a,this.y=s*o-i*l,this.z=i*a-r*o,this}projectOnVector(e){const n=e.lengthSq();if(n===0)return this.set(0,0,0);const i=e.dot(this)/n;return this.copy(e).multiplyScalar(i)}projectOnPlane(e){return Zf.copy(this).projectOnVector(e),this.sub(Zf)}reflect(e){return this.sub(Zf.copy(e).multiplyScalar(2*this.dot(e)))}angleTo(e){const n=Math.sqrt(this.lengthSq()*e.lengthSq());if(n===0)return Math.PI/2;const i=this.dot(e)/n;return Math.acos(Zt(i,-1,1))}distanceTo(e){return Math.sqrt(this.distanceToSquared(e))}distanceToSquared(e){const n=this.x-e.x,i=this.y-e.y,r=this.z-e.z;return n*n+i*i+r*r}manhattanDistanceTo(e){return Math.abs(this.x-e.x)+Math.abs(this.y-e.y)+Math.abs(this.z-e.z)}setFromSpherical(e){return this.setFromSphericalCoords(e.radius,e.phi,e.theta)}setFromSphericalCoords(e,n,i){const r=Math.sin(n)*e;return this.x=r*Math.sin(i),this.y=Math.cos(n)*e,this.z=r*Math.cos(i),this}setFromCylindrical(e){return this.setFromCylindricalCoords(e.radius,e.theta,e.y)}setFromCylindricalCoords(e,n,i){return this.x=e*Math.sin(n),this.y=i,this.z=e*Math.cos(n),this}setFromMatrixPosition(e){const n=e.elements;return this.x=n[12],this.y=n[13],this.z=n[14],this}setFromMatrixScale(e){const n=this.setFromMatrixColumn(e,0).length(),i=this.setFromMatrixColumn(e,1).length(),r=this.setFromMatrixColumn(e,2).length();return this.x=n,this.y=i,this.z=r,this}setFromMatrixColumn(e,n){return this.fromArray(e.elements,n*4)}setFromMatrix3Column(e,n){return this.fromArray(e.elements,n*3)}setFromEuler(e){return this.x=e._x,this.y=e._y,this.z=e._z,this}setFromColor(e){return this.x=e.r,this.y=e.g,this.z=e.b,this}equals(e){return e.x===this.x&&e.y===this.y&&e.z===this.z}fromArray(e,n=0){return this.x=e[n],this.y=e[n+1],this.z=e[n+2],this}toArray(e=[],n=0){return e[n]=this.x,e[n+1]=this.y,e[n+2]=this.z,e}fromBufferAttribute(e,n){return this.x=e.getX(n),this.y=e.getY(n),this.z=e.getZ(n),this}random(){return this.x=Math.random(),this.y=Math.random(),this.z=Math.random(),this}randomDirection(){const e=(Math.random()-.5)*2,n=Math.random()*Math.PI*2,i=Math.sqrt(1-e**2);return this.x=i*Math.cos(n),this.y=i*Math.sin(n),this.z=e,this}*[Symbol.iterator](){yield this.x,yield this.y,yield this.z}}const Zf=new B,Qv=new Rr;class ol{constructor(e=new B(1/0,1/0,1/0),n=new B(-1/0,-1/0,-1/0)){this.isBox3=!0,this.min=e,this.max=n}set(e,n){return this.min.copy(e),this.max.copy(n),this}setFromArray(e){this.makeEmpty();for(let n=0,i=e.length;n<i;n+=3)this.expandByPoint(zn.fromArray(e,n));return this}setFromBufferAttribute(e){this.makeEmpty();for(let n=0,i=e.count;n<i;n++)this.expandByPoint(zn.fromBufferAttribute(e,n));return this}setFromPoints(e){this.makeEmpty();for(let n=0,i=e.length;n<i;n++)this.expandByPoint(e[n]);return this}setFromCenterAndSize(e,n){const i=zn.copy(n).multiplyScalar(.5);return this.min.copy(e).sub(i),this.max.copy(e).add(i),this}setFromObject(e,n=!1){return this.makeEmpty(),this.expandByObject(e,n)}clone(){return new this.constructor().copy(this)}copy(e){return this.min.copy(e.min),this.max.copy(e.max),this}makeEmpty(){return this.min.x=this.min.y=this.min.z=1/0,this.max.x=this.max.y=this.max.z=-1/0,this}isEmpty(){return this.max.x<this.min.x||this.max.y<this.min.y||this.max.z<this.min.z}getCenter(e){return this.isEmpty()?e.set(0,0,0):e.addVectors(this.min,this.max).multiplyScalar(.5)}getSize(e){return this.isEmpty()?e.set(0,0,0):e.subVectors(this.max,this.min)}expandByPoint(e){return this.min.min(e),this.max.max(e),this}expandByVector(e){return this.min.sub(e),this.max.add(e),this}expandByScalar(e){return this.min.addScalar(-e),this.max.addScalar(e),this}expandByObject(e,n=!1){e.updateWorldMatrix(!1,!1);const i=e.geometry;if(i!==void 0){const s=i.getAttribute("position");if(n===!0&&s!==void 0&&e.isInstancedMesh!==!0)for(let o=0,a=s.count;o<a;o++)e.isMesh===!0?e.getVertexPosition(o,zn):zn.fromBufferAttribute(s,o),zn.applyMatrix4(e.matrixWorld),this.expandByPoint(zn);else e.boundingBox!==void 0?(e.boundingBox===null&&e.computeBoundingBox(),kl.copy(e.boundingBox)):(i.boundingBox===null&&i.computeBoundingBox(),kl.copy(i.boundingBox)),kl.applyMatrix4(e.matrixWorld),this.union(kl)}const r=e.children;for(let s=0,o=r.length;s<o;s++)this.expandByObject(r[s],n);return this}containsPoint(e){return!(e.x<this.min.x||e.x>this.max.x||e.y<this.min.y||e.y>this.max.y||e.z<this.min.z||e.z>this.max.z)}containsBox(e){return this.min.x<=e.min.x&&e.max.x<=this.max.x&&this.min.y<=e.min.y&&e.max.y<=this.max.y&&this.min.z<=e.min.z&&e.max.z<=this.max.z}getParameter(e,n){return n.set((e.x-this.min.x)/(this.max.x-this.min.x),(e.y-this.min.y)/(this.max.y-this.min.y),(e.z-this.min.z)/(this.max.z-this.min.z))}intersectsBox(e){return!(e.max.x<this.min.x||e.min.x>this.max.x||e.max.y<this.min.y||e.min.y>this.max.y||e.max.z<this.min.z||e.min.z>this.max.z)}intersectsSphere(e){return this.clampPoint(e.center,zn),zn.distanceToSquared(e.center)<=e.radius*e.radius}intersectsPlane(e){let n,i;return e.normal.x>0?(n=e.normal.x*this.min.x,i=e.normal.x*this.max.x):(n=e.normal.x*this.max.x,i=e.normal.x*this.min.x),e.normal.y>0?(n+=e.normal.y*this.min.y,i+=e.normal.y*this.max.y):(n+=e.normal.y*this.max.y,i+=e.normal.y*this.min.y),e.normal.z>0?(n+=e.normal.z*this.min.z,i+=e.normal.z*this.max.z):(n+=e.normal.z*this.max.z,i+=e.normal.z*this.min.z),n<=-e.constant&&i>=-e.constant}intersectsTriangle(e){if(this.isEmpty())return!1;this.getCenter(ra),zl.subVectors(this.max,ra),Ds.subVectors(e.a,ra),Is.subVectors(e.b,ra),Us.subVectors(e.c,ra),Xi.subVectors(Is,Ds),$i.subVectors(Us,Is),Gr.subVectors(Ds,Us);let n=[0,-Xi.z,Xi.y,0,-$i.z,$i.y,0,-Gr.z,Gr.y,Xi.z,0,-Xi.x,$i.z,0,-$i.x,Gr.z,0,-Gr.x,-Xi.y,Xi.x,0,-$i.y,$i.x,0,-Gr.y,Gr.x,0];return!Qf(n,Ds,Is,Us,zl)||(n=[1,0,0,0,1,0,0,0,1],!Qf(n,Ds,Is,Us,zl))?!1:(Bl.crossVectors(Xi,$i),n=[Bl.x,Bl.y,Bl.z],Qf(n,Ds,Is,Us,zl))}clampPoint(e,n){return n.copy(e).clamp(this.min,this.max)}distanceToPoint(e){return this.clampPoint(e,zn).distanceTo(e)}getBoundingSphere(e){return this.isEmpty()?e.makeEmpty():(this.getCenter(e.center),e.radius=this.getSize(zn).length()*.5),e}intersect(e){return this.min.max(e.min),this.max.min(e.max),this.isEmpty()&&this.makeEmpty(),this}union(e){return this.min.min(e.min),this.max.max(e.max),this}applyMatrix4(e){return this.isEmpty()?this:(gi[0].set(this.min.x,this.min.y,this.min.z).applyMatrix4(e),gi[1].set(this.min.x,this.min.y,this.max.z).applyMatrix4(e),gi[2].set(this.min.x,this.max.y,this.min.z).applyMatrix4(e),gi[3].set(this.min.x,this.max.y,this.max.z).applyMatrix4(e),gi[4].set(this.max.x,this.min.y,this.min.z).applyMatrix4(e),gi[5].set(this.max.x,this.min.y,this.max.z).applyMatrix4(e),gi[6].set(this.max.x,this.max.y,this.min.z).applyMatrix4(e),gi[7].set(this.max.x,this.max.y,this.max.z).applyMatrix4(e),this.setFromPoints(gi),this)}translate(e){return this.min.add(e),this.max.add(e),this}equals(e){return e.min.equals(this.min)&&e.max.equals(this.max)}}const gi=[new B,new B,new B,new B,new B,new B,new B,new B],zn=new B,kl=new ol,Ds=new B,Is=new B,Us=new B,Xi=new B,$i=new B,Gr=new B,ra=new B,zl=new B,Bl=new B,Vr=new B;function Qf(t,e,n,i,r){for(let s=0,o=t.length-3;s<=o;s+=3){Vr.fromArray(t,s);const a=r.x*Math.abs(Vr.x)+r.y*Math.abs(Vr.y)+r.z*Math.abs(Vr.z),l=e.dot(Vr),c=n.dot(Vr),f=i.dot(Vr);if(Math.max(-Math.max(l,c,f),Math.min(l,c,f))>a)return!1}return!0}const YR=new ol,sa=new B,Jf=new B;class Gu{constructor(e=new B,n=-1){this.isSphere=!0,this.center=e,this.radius=n}set(e,n){return this.center.copy(e),this.radius=n,this}setFromPoints(e,n){const i=this.center;n!==void 0?i.copy(n):YR.setFromPoints(e).getCenter(i);let r=0;for(let s=0,o=e.length;s<o;s++)r=Math.max(r,i.distanceToSquared(e[s]));return this.radius=Math.sqrt(r),this}copy(e){return this.center.copy(e.center),this.radius=e.radius,this}isEmpty(){return this.radius<0}makeEmpty(){return this.center.set(0,0,0),this.radius=-1,this}containsPoint(e){return e.distanceToSquared(this.center)<=this.radius*this.radius}distanceToPoint(e){return e.distanceTo(this.center)-this.radius}intersectsSphere(e){const n=this.radius+e.radius;return e.center.distanceToSquared(this.center)<=n*n}intersectsBox(e){return e.intersectsSphere(this)}intersectsPlane(e){return Math.abs(e.distanceToPoint(this.center))<=this.radius}clampPoint(e,n){const i=this.center.distanceToSquared(e);return n.copy(e),i>this.radius*this.radius&&(n.sub(this.center).normalize(),n.multiplyScalar(this.radius).add(this.center)),n}getBoundingBox(e){return this.isEmpty()?(e.makeEmpty(),e):(e.set(this.center,this.center),e.expandByScalar(this.radius),e)}applyMatrix4(e){return this.center.applyMatrix4(e),this.radius=this.radius*e.getMaxScaleOnAxis(),this}translate(e){return this.center.add(e),this}expandByPoint(e){if(this.isEmpty())return this.center.copy(e),this.radius=0,this;sa.subVectors(e,this.center);const n=sa.lengthSq();if(n>this.radius*this.radius){const i=Math.sqrt(n),r=(i-this.radius)*.5;this.center.addScaledVector(sa,r/i),this.radius+=r}return this}union(e){return e.isEmpty()?this:this.isEmpty()?(this.copy(e),this):(this.center.equals(e.center)===!0?this.radius=Math.max(this.radius,e.radius):(Jf.subVectors(e.center,this.center).setLength(e.radius),this.expandByPoint(sa.copy(e.center).add(Jf)),this.expandByPoint(sa.copy(e.center).sub(Jf))),this)}equals(e){return e.center.equals(this.center)&&e.radius===this.radius}clone(){return new this.constructor().copy(this)}}const vi=new B,ed=new B,Hl=new B,Yi=new B,td=new B,Gl=new B,nd=new B;class sm{constructor(e=new B,n=new B(0,0,-1)){this.origin=e,this.direction=n}set(e,n){return this.origin.copy(e),this.direction.copy(n),this}copy(e){return this.origin.copy(e.origin),this.direction.copy(e.direction),this}at(e,n){return n.copy(this.origin).addScaledVector(this.direction,e)}lookAt(e){return this.direction.copy(e).sub(this.origin).normalize(),this}recast(e){return this.origin.copy(this.at(e,vi)),this}closestPointToPoint(e,n){n.subVectors(e,this.origin);const i=n.dot(this.direction);return i<0?n.copy(this.origin):n.copy(this.origin).addScaledVector(this.direction,i)}distanceToPoint(e){return Math.sqrt(this.distanceSqToPoint(e))}distanceSqToPoint(e){const n=vi.subVectors(e,this.origin).dot(this.direction);return n<0?this.origin.distanceToSquared(e):(vi.copy(this.origin).addScaledVector(this.direction,n),vi.distanceToSquared(e))}distanceSqToSegment(e,n,i,r){ed.copy(e).add(n).multiplyScalar(.5),Hl.copy(n).sub(e).normalize(),Yi.copy(this.origin).sub(ed);const s=e.distanceTo(n)*.5,o=-this.direction.dot(Hl),a=Yi.dot(this.direction),l=-Yi.dot(Hl),c=Yi.lengthSq(),f=Math.abs(1-o*o);let h,u,p,v;if(f>0)if(h=o*l-a,u=o*a-l,v=s*f,h>=0)if(u>=-v)if(u<=v){const g=1/f;h*=g,u*=g,p=h*(h+o*u+2*a)+u*(o*h+u+2*l)+c}else u=s,h=Math.max(0,-(o*u+a)),p=-h*h+u*(u+2*l)+c;else u=-s,h=Math.max(0,-(o*u+a)),p=-h*h+u*(u+2*l)+c;else u<=-v?(h=Math.max(0,-(-o*s+a)),u=h>0?-s:Math.min(Math.max(-s,-l),s),p=-h*h+u*(u+2*l)+c):u<=v?(h=0,u=Math.min(Math.max(-s,-l),s),p=u*(u+2*l)+c):(h=Math.max(0,-(o*s+a)),u=h>0?s:Math.min(Math.max(-s,-l),s),p=-h*h+u*(u+2*l)+c);else u=o>0?-s:s,h=Math.max(0,-(o*u+a)),p=-h*h+u*(u+2*l)+c;return i&&i.copy(this.origin).addScaledVector(this.direction,h),r&&r.copy(ed).addScaledVector(Hl,u),p}intersectSphere(e,n){vi.subVectors(e.center,this.origin);const i=vi.dot(this.direction),r=vi.dot(vi)-i*i,s=e.radius*e.radius;if(r>s)return null;const o=Math.sqrt(s-r),a=i-o,l=i+o;return l<0?null:a<0?this.at(l,n):this.at(a,n)}intersectsSphere(e){return this.distanceSqToPoint(e.center)<=e.radius*e.radius}distanceToPlane(e){const n=e.normal.dot(this.direction);if(n===0)return e.distanceToPoint(this.origin)===0?0:null;const i=-(this.origin.dot(e.normal)+e.constant)/n;return i>=0?i:null}intersectPlane(e,n){const i=this.distanceToPlane(e);return i===null?null:this.at(i,n)}intersectsPlane(e){const n=e.distanceToPoint(this.origin);return n===0||e.normal.dot(this.direction)*n<0}intersectBox(e,n){let i,r,s,o,a,l;const c=1/this.direction.x,f=1/this.direction.y,h=1/this.direction.z,u=this.origin;return c>=0?(i=(e.min.x-u.x)*c,r=(e.max.x-u.x)*c):(i=(e.max.x-u.x)*c,r=(e.min.x-u.x)*c),f>=0?(s=(e.min.y-u.y)*f,o=(e.max.y-u.y)*f):(s=(e.max.y-u.y)*f,o=(e.min.y-u.y)*f),i>o||s>r||((s>i||isNaN(i))&&(i=s),(o<r||isNaN(r))&&(r=o),h>=0?(a=(e.min.z-u.z)*h,l=(e.max.z-u.z)*h):(a=(e.max.z-u.z)*h,l=(e.min.z-u.z)*h),i>l||a>r)||((a>i||i!==i)&&(i=a),(l<r||r!==r)&&(r=l),r<0)?null:this.at(i>=0?i:r,n)}intersectsBox(e){return this.intersectBox(e,vi)!==null}intersectTriangle(e,n,i,r,s){td.subVectors(n,e),Gl.subVectors(i,e),nd.crossVectors(td,Gl);let o=this.direction.dot(nd),a;if(o>0){if(r)return null;a=1}else if(o<0)a=-1,o=-o;else return null;Yi.subVectors(this.origin,e);const l=a*this.direction.dot(Gl.crossVectors(Yi,Gl));if(l<0)return null;const c=a*this.direction.dot(td.cross(Yi));if(c<0||l+c>o)return null;const f=-a*Yi.dot(nd);return f<0?null:this.at(f/o,s)}applyMatrix4(e){return this.origin.applyMatrix4(e),this.direction.transformDirection(e),this}equals(e){return e.origin.equals(this.origin)&&e.direction.equals(this.direction)}clone(){return new this.constructor().copy(this)}}class Mt{constructor(e,n,i,r,s,o,a,l,c,f,h,u,p,v,g,m){Mt.prototype.isMatrix4=!0,this.elements=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],e!==void 0&&this.set(e,n,i,r,s,o,a,l,c,f,h,u,p,v,g,m)}set(e,n,i,r,s,o,a,l,c,f,h,u,p,v,g,m){const d=this.elements;return d[0]=e,d[4]=n,d[8]=i,d[12]=r,d[1]=s,d[5]=o,d[9]=a,d[13]=l,d[2]=c,d[6]=f,d[10]=h,d[14]=u,d[3]=p,d[7]=v,d[11]=g,d[15]=m,this}identity(){return this.set(1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1),this}clone(){return new Mt().fromArray(this.elements)}copy(e){const n=this.elements,i=e.elements;return n[0]=i[0],n[1]=i[1],n[2]=i[2],n[3]=i[3],n[4]=i[4],n[5]=i[5],n[6]=i[6],n[7]=i[7],n[8]=i[8],n[9]=i[9],n[10]=i[10],n[11]=i[11],n[12]=i[12],n[13]=i[13],n[14]=i[14],n[15]=i[15],this}copyPosition(e){const n=this.elements,i=e.elements;return n[12]=i[12],n[13]=i[13],n[14]=i[14],this}setFromMatrix3(e){const n=e.elements;return this.set(n[0],n[3],n[6],0,n[1],n[4],n[7],0,n[2],n[5],n[8],0,0,0,0,1),this}extractBasis(e,n,i){return e.setFromMatrixColumn(this,0),n.setFromMatrixColumn(this,1),i.setFromMatrixColumn(this,2),this}makeBasis(e,n,i){return this.set(e.x,n.x,i.x,0,e.y,n.y,i.y,0,e.z,n.z,i.z,0,0,0,0,1),this}extractRotation(e){const n=this.elements,i=e.elements,r=1/Os.setFromMatrixColumn(e,0).length(),s=1/Os.setFromMatrixColumn(e,1).length(),o=1/Os.setFromMatrixColumn(e,2).length();return n[0]=i[0]*r,n[1]=i[1]*r,n[2]=i[2]*r,n[3]=0,n[4]=i[4]*s,n[5]=i[5]*s,n[6]=i[6]*s,n[7]=0,n[8]=i[8]*o,n[9]=i[9]*o,n[10]=i[10]*o,n[11]=0,n[12]=0,n[13]=0,n[14]=0,n[15]=1,this}makeRotationFromEuler(e){const n=this.elements,i=e.x,r=e.y,s=e.z,o=Math.cos(i),a=Math.sin(i),l=Math.cos(r),c=Math.sin(r),f=Math.cos(s),h=Math.sin(s);if(e.order==="XYZ"){const u=o*f,p=o*h,v=a*f,g=a*h;n[0]=l*f,n[4]=-l*h,n[8]=c,n[1]=p+v*c,n[5]=u-g*c,n[9]=-a*l,n[2]=g-u*c,n[6]=v+p*c,n[10]=o*l}else if(e.order==="YXZ"){const u=l*f,p=l*h,v=c*f,g=c*h;n[0]=u+g*a,n[4]=v*a-p,n[8]=o*c,n[1]=o*h,n[5]=o*f,n[9]=-a,n[2]=p*a-v,n[6]=g+u*a,n[10]=o*l}else if(e.order==="ZXY"){const u=l*f,p=l*h,v=c*f,g=c*h;n[0]=u-g*a,n[4]=-o*h,n[8]=v+p*a,n[1]=p+v*a,n[5]=o*f,n[9]=g-u*a,n[2]=-o*c,n[6]=a,n[10]=o*l}else if(e.order==="ZYX"){const u=o*f,p=o*h,v=a*f,g=a*h;n[0]=l*f,n[4]=v*c-p,n[8]=u*c+g,n[1]=l*h,n[5]=g*c+u,n[9]=p*c-v,n[2]=-c,n[6]=a*l,n[10]=o*l}else if(e.order==="YZX"){const u=o*l,p=o*c,v=a*l,g=a*c;n[0]=l*f,n[4]=g-u*h,n[8]=v*h+p,n[1]=h,n[5]=o*f,n[9]=-a*f,n[2]=-c*f,n[6]=p*h+v,n[10]=u-g*h}else if(e.order==="XZY"){const u=o*l,p=o*c,v=a*l,g=a*c;n[0]=l*f,n[4]=-h,n[8]=c*f,n[1]=u*h+g,n[5]=o*f,n[9]=p*h-v,n[2]=v*h-p,n[6]=a*f,n[10]=g*h+u}return n[3]=0,n[7]=0,n[11]=0,n[12]=0,n[13]=0,n[14]=0,n[15]=1,this}makeRotationFromQuaternion(e){return this.compose(qR,e,KR)}lookAt(e,n,i){const r=this.elements;return mn.subVectors(e,n),mn.lengthSq()===0&&(mn.z=1),mn.normalize(),qi.crossVectors(i,mn),qi.lengthSq()===0&&(Math.abs(i.z)===1?mn.x+=1e-4:mn.z+=1e-4,mn.normalize(),qi.crossVectors(i,mn)),qi.normalize(),Vl.crossVectors(mn,qi),r[0]=qi.x,r[4]=Vl.x,r[8]=mn.x,r[1]=qi.y,r[5]=Vl.y,r[9]=mn.y,r[2]=qi.z,r[6]=Vl.z,r[10]=mn.z,this}multiply(e){return this.multiplyMatrices(this,e)}premultiply(e){return this.multiplyMatrices(e,this)}multiplyMatrices(e,n){const i=e.elements,r=n.elements,s=this.elements,o=i[0],a=i[4],l=i[8],c=i[12],f=i[1],h=i[5],u=i[9],p=i[13],v=i[2],g=i[6],m=i[10],d=i[14],x=i[3],_=i[7],S=i[11],A=i[15],E=r[0],y=r[4],D=r[8],M=r[12],T=r[1],H=r[5],F=r[9],Q=r[13],L=r[2],k=r[6],V=r[10],Z=r[14],N=r[3],z=r[7],W=r[11],ee=r[15];return s[0]=o*E+a*T+l*L+c*N,s[4]=o*y+a*H+l*k+c*z,s[8]=o*D+a*F+l*V+c*W,s[12]=o*M+a*Q+l*Z+c*ee,s[1]=f*E+h*T+u*L+p*N,s[5]=f*y+h*H+u*k+p*z,s[9]=f*D+h*F+u*V+p*W,s[13]=f*M+h*Q+u*Z+p*ee,s[2]=v*E+g*T+m*L+d*N,s[6]=v*y+g*H+m*k+d*z,s[10]=v*D+g*F+m*V+d*W,s[14]=v*M+g*Q+m*Z+d*ee,s[3]=x*E+_*T+S*L+A*N,s[7]=x*y+_*H+S*k+A*z,s[11]=x*D+_*F+S*V+A*W,s[15]=x*M+_*Q+S*Z+A*ee,this}multiplyScalar(e){const n=this.elements;return n[0]*=e,n[4]*=e,n[8]*=e,n[12]*=e,n[1]*=e,n[5]*=e,n[9]*=e,n[13]*=e,n[2]*=e,n[6]*=e,n[10]*=e,n[14]*=e,n[3]*=e,n[7]*=e,n[11]*=e,n[15]*=e,this}determinant(){const e=this.elements,n=e[0],i=e[4],r=e[8],s=e[12],o=e[1],a=e[5],l=e[9],c=e[13],f=e[2],h=e[6],u=e[10],p=e[14],v=e[3],g=e[7],m=e[11],d=e[15];return v*(+s*l*h-r*c*h-s*a*u+i*c*u+r*a*p-i*l*p)+g*(+n*l*p-n*c*u+s*o*u-r*o*p+r*c*f-s*l*f)+m*(+n*c*h-n*a*p-s*o*h+i*o*p+s*a*f-i*c*f)+d*(-r*a*f-n*l*h+n*a*u+r*o*h-i*o*u+i*l*f)}transpose(){const e=this.elements;let n;return n=e[1],e[1]=e[4],e[4]=n,n=e[2],e[2]=e[8],e[8]=n,n=e[6],e[6]=e[9],e[9]=n,n=e[3],e[3]=e[12],e[12]=n,n=e[7],e[7]=e[13],e[13]=n,n=e[11],e[11]=e[14],e[14]=n,this}setPosition(e,n,i){const r=this.elements;return e.isVector3?(r[12]=e.x,r[13]=e.y,r[14]=e.z):(r[12]=e,r[13]=n,r[14]=i),this}invert(){const e=this.elements,n=e[0],i=e[1],r=e[2],s=e[3],o=e[4],a=e[5],l=e[6],c=e[7],f=e[8],h=e[9],u=e[10],p=e[11],v=e[12],g=e[13],m=e[14],d=e[15],x=h*m*c-g*u*c+g*l*p-a*m*p-h*l*d+a*u*d,_=v*u*c-f*m*c-v*l*p+o*m*p+f*l*d-o*u*d,S=f*g*c-v*h*c+v*a*p-o*g*p-f*a*d+o*h*d,A=v*h*l-f*g*l-v*a*u+o*g*u+f*a*m-o*h*m,E=n*x+i*_+r*S+s*A;if(E===0)return this.set(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);const y=1/E;return e[0]=x*y,e[1]=(g*u*s-h*m*s-g*r*p+i*m*p+h*r*d-i*u*d)*y,e[2]=(a*m*s-g*l*s+g*r*c-i*m*c-a*r*d+i*l*d)*y,e[3]=(h*l*s-a*u*s-h*r*c+i*u*c+a*r*p-i*l*p)*y,e[4]=_*y,e[5]=(f*m*s-v*u*s+v*r*p-n*m*p-f*r*d+n*u*d)*y,e[6]=(v*l*s-o*m*s-v*r*c+n*m*c+o*r*d-n*l*d)*y,e[7]=(o*u*s-f*l*s+f*r*c-n*u*c-o*r*p+n*l*p)*y,e[8]=S*y,e[9]=(v*h*s-f*g*s-v*i*p+n*g*p+f*i*d-n*h*d)*y,e[10]=(o*g*s-v*a*s+v*i*c-n*g*c-o*i*d+n*a*d)*y,e[11]=(f*a*s-o*h*s-f*i*c+n*h*c+o*i*p-n*a*p)*y,e[12]=A*y,e[13]=(f*g*r-v*h*r+v*i*u-n*g*u-f*i*m+n*h*m)*y,e[14]=(v*a*r-o*g*r-v*i*l+n*g*l+o*i*m-n*a*m)*y,e[15]=(o*h*r-f*a*r+f*i*l-n*h*l-o*i*u+n*a*u)*y,this}scale(e){const n=this.elements,i=e.x,r=e.y,s=e.z;return n[0]*=i,n[4]*=r,n[8]*=s,n[1]*=i,n[5]*=r,n[9]*=s,n[2]*=i,n[6]*=r,n[10]*=s,n[3]*=i,n[7]*=r,n[11]*=s,this}getMaxScaleOnAxis(){const e=this.elements,n=e[0]*e[0]+e[1]*e[1]+e[2]*e[2],i=e[4]*e[4]+e[5]*e[5]+e[6]*e[6],r=e[8]*e[8]+e[9]*e[9]+e[10]*e[10];return Math.sqrt(Math.max(n,i,r))}makeTranslation(e,n,i){return e.isVector3?this.set(1,0,0,e.x,0,1,0,e.y,0,0,1,e.z,0,0,0,1):this.set(1,0,0,e,0,1,0,n,0,0,1,i,0,0,0,1),this}makeRotationX(e){const n=Math.cos(e),i=Math.sin(e);return this.set(1,0,0,0,0,n,-i,0,0,i,n,0,0,0,0,1),this}makeRotationY(e){const n=Math.cos(e),i=Math.sin(e);return this.set(n,0,i,0,0,1,0,0,-i,0,n,0,0,0,0,1),this}makeRotationZ(e){const n=Math.cos(e),i=Math.sin(e);return this.set(n,-i,0,0,i,n,0,0,0,0,1,0,0,0,0,1),this}makeRotationAxis(e,n){const i=Math.cos(n),r=Math.sin(n),s=1-i,o=e.x,a=e.y,l=e.z,c=s*o,f=s*a;return this.set(c*o+i,c*a-r*l,c*l+r*a,0,c*a+r*l,f*a+i,f*l-r*o,0,c*l-r*a,f*l+r*o,s*l*l+i,0,0,0,0,1),this}makeScale(e,n,i){return this.set(e,0,0,0,0,n,0,0,0,0,i,0,0,0,0,1),this}makeShear(e,n,i,r,s,o){return this.set(1,i,s,0,e,1,o,0,n,r,1,0,0,0,0,1),this}compose(e,n,i){const r=this.elements,s=n._x,o=n._y,a=n._z,l=n._w,c=s+s,f=o+o,h=a+a,u=s*c,p=s*f,v=s*h,g=o*f,m=o*h,d=a*h,x=l*c,_=l*f,S=l*h,A=i.x,E=i.y,y=i.z;return r[0]=(1-(g+d))*A,r[1]=(p+S)*A,r[2]=(v-_)*A,r[3]=0,r[4]=(p-S)*E,r[5]=(1-(u+d))*E,r[6]=(m+x)*E,r[7]=0,r[8]=(v+_)*y,r[9]=(m-x)*y,r[10]=(1-(u+g))*y,r[11]=0,r[12]=e.x,r[13]=e.y,r[14]=e.z,r[15]=1,this}decompose(e,n,i){const r=this.elements;let s=Os.set(r[0],r[1],r[2]).length();const o=Os.set(r[4],r[5],r[6]).length(),a=Os.set(r[8],r[9],r[10]).length();this.determinant()<0&&(s=-s),e.x=r[12],e.y=r[13],e.z=r[14],Bn.copy(this);const c=1/s,f=1/o,h=1/a;return Bn.elements[0]*=c,Bn.elements[1]*=c,Bn.elements[2]*=c,Bn.elements[4]*=f,Bn.elements[5]*=f,Bn.elements[6]*=f,Bn.elements[8]*=h,Bn.elements[9]*=h,Bn.elements[10]*=h,n.setFromRotationMatrix(Bn),i.x=s,i.y=o,i.z=a,this}makePerspective(e,n,i,r,s,o,a=Ri){const l=this.elements,c=2*s/(n-e),f=2*s/(i-r),h=(n+e)/(n-e),u=(i+r)/(i-r);let p,v;if(a===Ri)p=-(o+s)/(o-s),v=-2*o*s/(o-s);else if(a===uu)p=-o/(o-s),v=-o*s/(o-s);else throw new Error("THREE.Matrix4.makePerspective(): Invalid coordinate system: "+a);return l[0]=c,l[4]=0,l[8]=h,l[12]=0,l[1]=0,l[5]=f,l[9]=u,l[13]=0,l[2]=0,l[6]=0,l[10]=p,l[14]=v,l[3]=0,l[7]=0,l[11]=-1,l[15]=0,this}makeOrthographic(e,n,i,r,s,o,a=Ri){const l=this.elements,c=1/(n-e),f=1/(i-r),h=1/(o-s),u=(n+e)*c,p=(i+r)*f;let v,g;if(a===Ri)v=(o+s)*h,g=-2*h;else if(a===uu)v=s*h,g=-1*h;else throw new Error("THREE.Matrix4.makeOrthographic(): Invalid coordinate system: "+a);return l[0]=2*c,l[4]=0,l[8]=0,l[12]=-u,l[1]=0,l[5]=2*f,l[9]=0,l[13]=-p,l[2]=0,l[6]=0,l[10]=g,l[14]=-v,l[3]=0,l[7]=0,l[11]=0,l[15]=1,this}equals(e){const n=this.elements,i=e.elements;for(let r=0;r<16;r++)if(n[r]!==i[r])return!1;return!0}fromArray(e,n=0){for(let i=0;i<16;i++)this.elements[i]=e[i+n];return this}toArray(e=[],n=0){const i=this.elements;return e[n]=i[0],e[n+1]=i[1],e[n+2]=i[2],e[n+3]=i[3],e[n+4]=i[4],e[n+5]=i[5],e[n+6]=i[6],e[n+7]=i[7],e[n+8]=i[8],e[n+9]=i[9],e[n+10]=i[10],e[n+11]=i[11],e[n+12]=i[12],e[n+13]=i[13],e[n+14]=i[14],e[n+15]=i[15],e}}const Os=new B,Bn=new Mt,qR=new B(0,0,0),KR=new B(1,1,1),qi=new B,Vl=new B,mn=new B,Jv=new Mt,e_=new Rr;class Vu{constructor(e=0,n=0,i=0,r=Vu.DEFAULT_ORDER){this.isEuler=!0,this._x=e,this._y=n,this._z=i,this._order=r}get x(){return this._x}set x(e){this._x=e,this._onChangeCallback()}get y(){return this._y}set y(e){this._y=e,this._onChangeCallback()}get z(){return this._z}set z(e){this._z=e,this._onChangeCallback()}get order(){return this._order}set order(e){this._order=e,this._onChangeCallback()}set(e,n,i,r=this._order){return this._x=e,this._y=n,this._z=i,this._order=r,this._onChangeCallback(),this}clone(){return new this.constructor(this._x,this._y,this._z,this._order)}copy(e){return this._x=e._x,this._y=e._y,this._z=e._z,this._order=e._order,this._onChangeCallback(),this}setFromRotationMatrix(e,n=this._order,i=!0){const r=e.elements,s=r[0],o=r[4],a=r[8],l=r[1],c=r[5],f=r[9],h=r[2],u=r[6],p=r[10];switch(n){case"XYZ":this._y=Math.asin(Zt(a,-1,1)),Math.abs(a)<.9999999?(this._x=Math.atan2(-f,p),this._z=Math.atan2(-o,s)):(this._x=Math.atan2(u,c),this._z=0);break;case"YXZ":this._x=Math.asin(-Zt(f,-1,1)),Math.abs(f)<.9999999?(this._y=Math.atan2(a,p),this._z=Math.atan2(l,c)):(this._y=Math.atan2(-h,s),this._z=0);break;case"ZXY":this._x=Math.asin(Zt(u,-1,1)),Math.abs(u)<.9999999?(this._y=Math.atan2(-h,p),this._z=Math.atan2(-o,c)):(this._y=0,this._z=Math.atan2(l,s));break;case"ZYX":this._y=Math.asin(-Zt(h,-1,1)),Math.abs(h)<.9999999?(this._x=Math.atan2(u,p),this._z=Math.atan2(l,s)):(this._x=0,this._z=Math.atan2(-o,c));break;case"YZX":this._z=Math.asin(Zt(l,-1,1)),Math.abs(l)<.9999999?(this._x=Math.atan2(-f,c),this._y=Math.atan2(-h,s)):(this._x=0,this._y=Math.atan2(a,p));break;case"XZY":this._z=Math.asin(-Zt(o,-1,1)),Math.abs(o)<.9999999?(this._x=Math.atan2(u,c),this._y=Math.atan2(a,s)):(this._x=Math.atan2(-f,p),this._y=0);break;default:console.warn("THREE.Euler: .setFromRotationMatrix() encountered an unknown order: "+n)}return this._order=n,i===!0&&this._onChangeCallback(),this}setFromQuaternion(e,n,i){return Jv.makeRotationFromQuaternion(e),this.setFromRotationMatrix(Jv,n,i)}setFromVector3(e,n=this._order){return this.set(e.x,e.y,e.z,n)}reorder(e){return e_.setFromEuler(this),this.setFromQuaternion(e_,e)}equals(e){return e._x===this._x&&e._y===this._y&&e._z===this._z&&e._order===this._order}fromArray(e){return this._x=e[0],this._y=e[1],this._z=e[2],e[3]!==void 0&&(this._order=e[3]),this._onChangeCallback(),this}toArray(e=[],n=0){return e[n]=this._x,e[n+1]=this._y,e[n+2]=this._z,e[n+3]=this._order,e}_onChange(e){return this._onChangeCallback=e,this}_onChangeCallback(){}*[Symbol.iterator](){yield this._x,yield this._y,yield this._z,yield this._order}}Vu.DEFAULT_ORDER="XYZ";class cE{constructor(){this.mask=1}set(e){this.mask=(1<<e|0)>>>0}enable(e){this.mask|=1<<e|0}enableAll(){this.mask=-1}toggle(e){this.mask^=1<<e|0}disable(e){this.mask&=~(1<<e|0)}disableAll(){this.mask=0}test(e){return(this.mask&e.mask)!==0}isEnabled(e){return(this.mask&(1<<e|0))!==0}}let ZR=0;const t_=new B,Fs=new Rr,_i=new Mt,Wl=new B,oa=new B,QR=new B,JR=new Rr,n_=new B(1,0,0),i_=new B(0,1,0),r_=new B(0,0,1),eP={type:"added"},tP={type:"removed"};class Ut extends Es{constructor(){super(),this.isObject3D=!0,Object.defineProperty(this,"id",{value:ZR++}),this.uuid=sl(),this.name="",this.type="Object3D",this.parent=null,this.children=[],this.up=Ut.DEFAULT_UP.clone();const e=new B,n=new Vu,i=new Rr,r=new B(1,1,1);function s(){i.setFromEuler(n,!1)}function o(){n.setFromQuaternion(i,void 0,!1)}n._onChange(s),i._onChange(o),Object.defineProperties(this,{position:{configurable:!0,enumerable:!0,value:e},rotation:{configurable:!0,enumerable:!0,value:n},quaternion:{configurable:!0,enumerable:!0,value:i},scale:{configurable:!0,enumerable:!0,value:r},modelViewMatrix:{value:new Mt},normalMatrix:{value:new Ye}}),this.matrix=new Mt,this.matrixWorld=new Mt,this.matrixAutoUpdate=Ut.DEFAULT_MATRIX_AUTO_UPDATE,this.matrixWorldAutoUpdate=Ut.DEFAULT_MATRIX_WORLD_AUTO_UPDATE,this.matrixWorldNeedsUpdate=!1,this.layers=new cE,this.visible=!0,this.castShadow=!1,this.receiveShadow=!1,this.frustumCulled=!0,this.renderOrder=0,this.animations=[],this.userData={}}onBeforeShadow(){}onAfterShadow(){}onBeforeRender(){}onAfterRender(){}applyMatrix4(e){this.matrixAutoUpdate&&this.updateMatrix(),this.matrix.premultiply(e),this.matrix.decompose(this.position,this.quaternion,this.scale)}applyQuaternion(e){return this.quaternion.premultiply(e),this}setRotationFromAxisAngle(e,n){this.quaternion.setFromAxisAngle(e,n)}setRotationFromEuler(e){this.quaternion.setFromEuler(e,!0)}setRotationFromMatrix(e){this.quaternion.setFromRotationMatrix(e)}setRotationFromQuaternion(e){this.quaternion.copy(e)}rotateOnAxis(e,n){return Fs.setFromAxisAngle(e,n),this.quaternion.multiply(Fs),this}rotateOnWorldAxis(e,n){return Fs.setFromAxisAngle(e,n),this.quaternion.premultiply(Fs),this}rotateX(e){return this.rotateOnAxis(n_,e)}rotateY(e){return this.rotateOnAxis(i_,e)}rotateZ(e){return this.rotateOnAxis(r_,e)}translateOnAxis(e,n){return t_.copy(e).applyQuaternion(this.quaternion),this.position.add(t_.multiplyScalar(n)),this}translateX(e){return this.translateOnAxis(n_,e)}translateY(e){return this.translateOnAxis(i_,e)}translateZ(e){return this.translateOnAxis(r_,e)}localToWorld(e){return this.updateWorldMatrix(!0,!1),e.applyMatrix4(this.matrixWorld)}worldToLocal(e){return this.updateWorldMatrix(!0,!1),e.applyMatrix4(_i.copy(this.matrixWorld).invert())}lookAt(e,n,i){e.isVector3?Wl.copy(e):Wl.set(e,n,i);const r=this.parent;this.updateWorldMatrix(!0,!1),oa.setFromMatrixPosition(this.matrixWorld),this.isCamera||this.isLight?_i.lookAt(oa,Wl,this.up):_i.lookAt(Wl,oa,this.up),this.quaternion.setFromRotationMatrix(_i),r&&(_i.extractRotation(r.matrixWorld),Fs.setFromRotationMatrix(_i),this.quaternion.premultiply(Fs.invert()))}add(e){if(arguments.length>1){for(let n=0;n<arguments.length;n++)this.add(arguments[n]);return this}return e===this?(console.error("THREE.Object3D.add: object can't be added as a child of itself.",e),this):(e&&e.isObject3D?(e.parent!==null&&e.parent.remove(e),e.parent=this,this.children.push(e),e.dispatchEvent(eP)):console.error("THREE.Object3D.add: object not an instance of THREE.Object3D.",e),this)}remove(e){if(arguments.length>1){for(let i=0;i<arguments.length;i++)this.remove(arguments[i]);return this}const n=this.children.indexOf(e);return n!==-1&&(e.parent=null,this.children.splice(n,1),e.dispatchEvent(tP)),this}removeFromParent(){const e=this.parent;return e!==null&&e.remove(this),this}clear(){return this.remove(...this.children)}attach(e){return this.updateWorldMatrix(!0,!1),_i.copy(this.matrixWorld).invert(),e.parent!==null&&(e.parent.updateWorldMatrix(!0,!1),_i.multiply(e.parent.matrixWorld)),e.applyMatrix4(_i),this.add(e),e.updateWorldMatrix(!1,!0),this}getObjectById(e){return this.getObjectByProperty("id",e)}getObjectByName(e){return this.getObjectByProperty("name",e)}getObjectByProperty(e,n){if(this[e]===n)return this;for(let i=0,r=this.children.length;i<r;i++){const o=this.children[i].getObjectByProperty(e,n);if(o!==void 0)return o}}getObjectsByProperty(e,n,i=[]){this[e]===n&&i.push(this);const r=this.children;for(let s=0,o=r.length;s<o;s++)r[s].getObjectsByProperty(e,n,i);return i}getWorldPosition(e){return this.updateWorldMatrix(!0,!1),e.setFromMatrixPosition(this.matrixWorld)}getWorldQuaternion(e){return this.updateWorldMatrix(!0,!1),this.matrixWorld.decompose(oa,e,QR),e}getWorldScale(e){return this.updateWorldMatrix(!0,!1),this.matrixWorld.decompose(oa,JR,e),e}getWorldDirection(e){this.updateWorldMatrix(!0,!1);const n=this.matrixWorld.elements;return e.set(n[8],n[9],n[10]).normalize()}raycast(){}traverse(e){e(this);const n=this.children;for(let i=0,r=n.length;i<r;i++)n[i].traverse(e)}traverseVisible(e){if(this.visible===!1)return;e(this);const n=this.children;for(let i=0,r=n.length;i<r;i++)n[i].traverseVisible(e)}traverseAncestors(e){const n=this.parent;n!==null&&(e(n),n.traverseAncestors(e))}updateMatrix(){this.matrix.compose(this.position,this.quaternion,this.scale),this.matrixWorldNeedsUpdate=!0}updateMatrixWorld(e){this.matrixAutoUpdate&&this.updateMatrix(),(this.matrixWorldNeedsUpdate||e)&&(this.parent===null?this.matrixWorld.copy(this.matrix):this.matrixWorld.multiplyMatrices(this.parent.matrixWorld,this.matrix),this.matrixWorldNeedsUpdate=!1,e=!0);const n=this.children;for(let i=0,r=n.length;i<r;i++){const s=n[i];(s.matrixWorldAutoUpdate===!0||e===!0)&&s.updateMatrixWorld(e)}}updateWorldMatrix(e,n){const i=this.parent;if(e===!0&&i!==null&&i.matrixWorldAutoUpdate===!0&&i.updateWorldMatrix(!0,!1),this.matrixAutoUpdate&&this.updateMatrix(),this.parent===null?this.matrixWorld.copy(this.matrix):this.matrixWorld.multiplyMatrices(this.parent.matrixWorld,this.matrix),n===!0){const r=this.children;for(let s=0,o=r.length;s<o;s++){const a=r[s];a.matrixWorldAutoUpdate===!0&&a.updateWorldMatrix(!1,!0)}}}toJSON(e){const n=e===void 0||typeof e=="string",i={};n&&(e={geometries:{},materials:{},textures:{},images:{},shapes:{},skeletons:{},animations:{},nodes:{}},i.metadata={version:4.6,type:"Object",generator:"Object3D.toJSON"});const r={};r.uuid=this.uuid,r.type=this.type,this.name!==""&&(r.name=this.name),this.castShadow===!0&&(r.castShadow=!0),this.receiveShadow===!0&&(r.receiveShadow=!0),this.visible===!1&&(r.visible=!1),this.frustumCulled===!1&&(r.frustumCulled=!1),this.renderOrder!==0&&(r.renderOrder=this.renderOrder),Object.keys(this.userData).length>0&&(r.userData=this.userData),r.layers=this.layers.mask,r.matrix=this.matrix.toArray(),r.up=this.up.toArray(),this.matrixAutoUpdate===!1&&(r.matrixAutoUpdate=!1),this.isInstancedMesh&&(r.type="InstancedMesh",r.count=this.count,r.instanceMatrix=this.instanceMatrix.toJSON(),this.instanceColor!==null&&(r.instanceColor=this.instanceColor.toJSON())),this.isBatchedMesh&&(r.type="BatchedMesh",r.perObjectFrustumCulled=this.perObjectFrustumCulled,r.sortObjects=this.sortObjects,r.drawRanges=this._drawRanges,r.reservedRanges=this._reservedRanges,r.visibility=this._visibility,r.active=this._active,r.bounds=this._bounds.map(a=>({boxInitialized:a.boxInitialized,boxMin:a.box.min.toArray(),boxMax:a.box.max.toArray(),sphereInitialized:a.sphereInitialized,sphereRadius:a.sphere.radius,sphereCenter:a.sphere.center.toArray()})),r.maxGeometryCount=this._maxGeometryCount,r.maxVertexCount=this._maxVertexCount,r.maxIndexCount=this._maxIndexCount,r.geometryInitialized=this._geometryInitialized,r.geometryCount=this._geometryCount,r.matricesTexture=this._matricesTexture.toJSON(e),this.boundingSphere!==null&&(r.boundingSphere={center:r.boundingSphere.center.toArray(),radius:r.boundingSphere.radius}),this.boundingBox!==null&&(r.boundingBox={min:r.boundingBox.min.toArray(),max:r.boundingBox.max.toArray()}));function s(a,l){return a[l.uuid]===void 0&&(a[l.uuid]=l.toJSON(e)),l.uuid}if(this.isScene)this.background&&(this.background.isColor?r.background=this.background.toJSON():this.background.isTexture&&(r.background=this.background.toJSON(e).uuid)),this.environment&&this.environment.isTexture&&this.environment.isRenderTargetTexture!==!0&&(r.environment=this.environment.toJSON(e).uuid);else if(this.isMesh||this.isLine||this.isPoints){r.geometry=s(e.geometries,this.geometry);const a=this.geometry.parameters;if(a!==void 0&&a.shapes!==void 0){const l=a.shapes;if(Array.isArray(l))for(let c=0,f=l.length;c<f;c++){const h=l[c];s(e.shapes,h)}else s(e.shapes,l)}}if(this.isSkinnedMesh&&(r.bindMode=this.bindMode,r.bindMatrix=this.bindMatrix.toArray(),this.skeleton!==void 0&&(s(e.skeletons,this.skeleton),r.skeleton=this.skeleton.uuid)),this.material!==void 0)if(Array.isArray(this.material)){const a=[];for(let l=0,c=this.material.length;l<c;l++)a.push(s(e.materials,this.material[l]));r.material=a}else r.material=s(e.materials,this.material);if(this.children.length>0){r.children=[];for(let a=0;a<this.children.length;a++)r.children.push(this.children[a].toJSON(e).object)}if(this.animations.length>0){r.animations=[];for(let a=0;a<this.animations.length;a++){const l=this.animations[a];r.animations.push(s(e.animations,l))}}if(n){const a=o(e.geometries),l=o(e.materials),c=o(e.textures),f=o(e.images),h=o(e.shapes),u=o(e.skeletons),p=o(e.animations),v=o(e.nodes);a.length>0&&(i.geometries=a),l.length>0&&(i.materials=l),c.length>0&&(i.textures=c),f.length>0&&(i.images=f),h.length>0&&(i.shapes=h),u.length>0&&(i.skeletons=u),p.length>0&&(i.animations=p),v.length>0&&(i.nodes=v)}return i.object=r,i;function o(a){const l=[];for(const c in a){const f=a[c];delete f.metadata,l.push(f)}return l}}clone(e){return new this.constructor().copy(this,e)}copy(e,n=!0){if(this.name=e.name,this.up.copy(e.up),this.position.copy(e.position),this.rotation.order=e.rotation.order,this.quaternion.copy(e.quaternion),this.scale.copy(e.scale),this.matrix.copy(e.matrix),this.matrixWorld.copy(e.matrixWorld),this.matrixAutoUpdate=e.matrixAutoUpdate,this.matrixWorldAutoUpdate=e.matrixWorldAutoUpdate,this.matrixWorldNeedsUpdate=e.matrixWorldNeedsUpdate,this.layers.mask=e.layers.mask,this.visible=e.visible,this.castShadow=e.castShadow,this.receiveShadow=e.receiveShadow,this.frustumCulled=e.frustumCulled,this.renderOrder=e.renderOrder,this.animations=e.animations.slice(),this.userData=JSON.parse(JSON.stringify(e.userData)),n===!0)for(let i=0;i<e.children.length;i++){const r=e.children[i];this.add(r.clone())}return this}}Ut.DEFAULT_UP=new B(0,1,0);Ut.DEFAULT_MATRIX_AUTO_UPDATE=!0;Ut.DEFAULT_MATRIX_WORLD_AUTO_UPDATE=!0;const Hn=new B,xi=new B,id=new B,yi=new B,ks=new B,zs=new B,s_=new B,rd=new B,sd=new B,od=new B;let jl=!1;class jn{constructor(e=new B,n=new B,i=new B){this.a=e,this.b=n,this.c=i}static getNormal(e,n,i,r){r.subVectors(i,n),Hn.subVectors(e,n),r.cross(Hn);const s=r.lengthSq();return s>0?r.multiplyScalar(1/Math.sqrt(s)):r.set(0,0,0)}static getBarycoord(e,n,i,r,s){Hn.subVectors(r,n),xi.subVectors(i,n),id.subVectors(e,n);const o=Hn.dot(Hn),a=Hn.dot(xi),l=Hn.dot(id),c=xi.dot(xi),f=xi.dot(id),h=o*c-a*a;if(h===0)return s.set(0,0,0),null;const u=1/h,p=(c*l-a*f)*u,v=(o*f-a*l)*u;return s.set(1-p-v,v,p)}static containsPoint(e,n,i,r){return this.getBarycoord(e,n,i,r,yi)===null?!1:yi.x>=0&&yi.y>=0&&yi.x+yi.y<=1}static getUV(e,n,i,r,s,o,a,l){return jl===!1&&(console.warn("THREE.Triangle.getUV() has been renamed to THREE.Triangle.getInterpolation()."),jl=!0),this.getInterpolation(e,n,i,r,s,o,a,l)}static getInterpolation(e,n,i,r,s,o,a,l){return this.getBarycoord(e,n,i,r,yi)===null?(l.x=0,l.y=0,"z"in l&&(l.z=0),"w"in l&&(l.w=0),null):(l.setScalar(0),l.addScaledVector(s,yi.x),l.addScaledVector(o,yi.y),l.addScaledVector(a,yi.z),l)}static isFrontFacing(e,n,i,r){return Hn.subVectors(i,n),xi.subVectors(e,n),Hn.cross(xi).dot(r)<0}set(e,n,i){return this.a.copy(e),this.b.copy(n),this.c.copy(i),this}setFromPointsAndIndices(e,n,i,r){return this.a.copy(e[n]),this.b.copy(e[i]),this.c.copy(e[r]),this}setFromAttributeAndIndices(e,n,i,r){return this.a.fromBufferAttribute(e,n),this.b.fromBufferAttribute(e,i),this.c.fromBufferAttribute(e,r),this}clone(){return new this.constructor().copy(this)}copy(e){return this.a.copy(e.a),this.b.copy(e.b),this.c.copy(e.c),this}getArea(){return Hn.subVectors(this.c,this.b),xi.subVectors(this.a,this.b),Hn.cross(xi).length()*.5}getMidpoint(e){return e.addVectors(this.a,this.b).add(this.c).multiplyScalar(1/3)}getNormal(e){return jn.getNormal(this.a,this.b,this.c,e)}getPlane(e){return e.setFromCoplanarPoints(this.a,this.b,this.c)}getBarycoord(e,n){return jn.getBarycoord(e,this.a,this.b,this.c,n)}getUV(e,n,i,r,s){return jl===!1&&(console.warn("THREE.Triangle.getUV() has been renamed to THREE.Triangle.getInterpolation()."),jl=!0),jn.getInterpolation(e,this.a,this.b,this.c,n,i,r,s)}getInterpolation(e,n,i,r,s){return jn.getInterpolation(e,this.a,this.b,this.c,n,i,r,s)}containsPoint(e){return jn.containsPoint(e,this.a,this.b,this.c)}isFrontFacing(e){return jn.isFrontFacing(this.a,this.b,this.c,e)}intersectsBox(e){return e.intersectsTriangle(this)}closestPointToPoint(e,n){const i=this.a,r=this.b,s=this.c;let o,a;ks.subVectors(r,i),zs.subVectors(s,i),rd.subVectors(e,i);const l=ks.dot(rd),c=zs.dot(rd);if(l<=0&&c<=0)return n.copy(i);sd.subVectors(e,r);const f=ks.dot(sd),h=zs.dot(sd);if(f>=0&&h<=f)return n.copy(r);const u=l*h-f*c;if(u<=0&&l>=0&&f<=0)return o=l/(l-f),n.copy(i).addScaledVector(ks,o);od.subVectors(e,s);const p=ks.dot(od),v=zs.dot(od);if(v>=0&&p<=v)return n.copy(s);const g=p*c-l*v;if(g<=0&&c>=0&&v<=0)return a=c/(c-v),n.copy(i).addScaledVector(zs,a);const m=f*v-p*h;if(m<=0&&h-f>=0&&p-v>=0)return s_.subVectors(s,r),a=(h-f)/(h-f+(p-v)),n.copy(r).addScaledVector(s_,a);const d=1/(m+g+u);return o=g*d,a=u*d,n.copy(i).addScaledVector(ks,o).addScaledVector(zs,a)}equals(e){return e.a.equals(this.a)&&e.b.equals(this.b)&&e.c.equals(this.c)}}const uE={aliceblue:15792383,antiquewhite:16444375,aqua:65535,aquamarine:8388564,azure:15794175,beige:16119260,bisque:16770244,black:0,blanchedalmond:16772045,blue:255,blueviolet:9055202,brown:10824234,burlywood:14596231,cadetblue:6266528,chartreuse:8388352,chocolate:13789470,coral:16744272,cornflowerblue:6591981,cornsilk:16775388,crimson:14423100,cyan:65535,darkblue:139,darkcyan:35723,darkgoldenrod:12092939,darkgray:11119017,darkgreen:25600,darkgrey:11119017,darkkhaki:12433259,darkmagenta:9109643,darkolivegreen:5597999,darkorange:16747520,darkorchid:10040012,darkred:9109504,darksalmon:15308410,darkseagreen:9419919,darkslateblue:4734347,darkslategray:3100495,darkslategrey:3100495,darkturquoise:52945,darkviolet:9699539,deeppink:16716947,deepskyblue:49151,dimgray:6908265,dimgrey:6908265,dodgerblue:2003199,firebrick:11674146,floralwhite:16775920,forestgreen:2263842,fuchsia:16711935,gainsboro:14474460,ghostwhite:16316671,gold:16766720,goldenrod:14329120,gray:8421504,green:32768,greenyellow:11403055,grey:8421504,honeydew:15794160,hotpink:16738740,indianred:13458524,indigo:4915330,ivory:16777200,khaki:15787660,lavender:15132410,lavenderblush:16773365,lawngreen:8190976,lemonchiffon:16775885,lightblue:11393254,lightcoral:15761536,lightcyan:14745599,lightgoldenrodyellow:16448210,lightgray:13882323,lightgreen:9498256,lightgrey:13882323,lightpink:16758465,lightsalmon:16752762,lightseagreen:2142890,lightskyblue:8900346,lightslategray:7833753,lightslategrey:7833753,lightsteelblue:11584734,lightyellow:16777184,lime:65280,limegreen:3329330,linen:16445670,magenta:16711935,maroon:8388608,mediumaquamarine:6737322,mediumblue:205,mediumorchid:12211667,mediumpurple:9662683,mediumseagreen:3978097,mediumslateblue:8087790,mediumspringgreen:64154,mediumturquoise:4772300,mediumvioletred:13047173,midnightblue:1644912,mintcream:16121850,mistyrose:16770273,moccasin:16770229,navajowhite:16768685,navy:128,oldlace:16643558,olive:8421376,olivedrab:7048739,orange:16753920,orangered:16729344,orchid:14315734,palegoldenrod:15657130,palegreen:10025880,paleturquoise:11529966,palevioletred:14381203,papayawhip:16773077,peachpuff:16767673,peru:13468991,pink:16761035,plum:14524637,powderblue:11591910,purple:8388736,rebeccapurple:6697881,red:16711680,rosybrown:12357519,royalblue:4286945,saddlebrown:9127187,salmon:16416882,sandybrown:16032864,seagreen:3050327,seashell:16774638,sienna:10506797,silver:12632256,skyblue:8900331,slateblue:6970061,slategray:7372944,slategrey:7372944,snow:16775930,springgreen:65407,steelblue:4620980,tan:13808780,teal:32896,thistle:14204888,tomato:16737095,turquoise:4251856,violet:15631086,wheat:16113331,white:16777215,whitesmoke:16119285,yellow:16776960,yellowgreen:10145074},Ki={h:0,s:0,l:0},Xl={h:0,s:0,l:0};function ad(t,e,n){return n<0&&(n+=1),n>1&&(n-=1),n<1/6?t+(e-t)*6*n:n<1/2?e:n<2/3?t+(e-t)*6*(2/3-n):t}class Ke{constructor(e,n,i){return this.isColor=!0,this.r=1,this.g=1,this.b=1,this.set(e,n,i)}set(e,n,i){if(n===void 0&&i===void 0){const r=e;r&&r.isColor?this.copy(r):typeof r=="number"?this.setHex(r):typeof r=="string"&&this.setStyle(r)}else this.setRGB(e,n,i);return this}setScalar(e){return this.r=e,this.g=e,this.b=e,this}setHex(e,n=Nt){return e=Math.floor(e),this.r=(e>>16&255)/255,this.g=(e>>8&255)/255,this.b=(e&255)/255,st.toWorkingColorSpace(this,n),this}setRGB(e,n,i,r=st.workingColorSpace){return this.r=e,this.g=n,this.b=i,st.toWorkingColorSpace(this,r),this}setHSL(e,n,i,r=st.workingColorSpace){if(e=BR(e,1),n=Zt(n,0,1),i=Zt(i,0,1),n===0)this.r=this.g=this.b=i;else{const s=i<=.5?i*(1+n):i+n-i*n,o=2*i-s;this.r=ad(o,s,e+1/3),this.g=ad(o,s,e),this.b=ad(o,s,e-1/3)}return st.toWorkingColorSpace(this,r),this}setStyle(e,n=Nt){function i(s){s!==void 0&&parseFloat(s)<1&&console.warn("THREE.Color: Alpha component of "+e+" will be ignored.")}let r;if(r=/^(\w+)\(([^\)]*)\)/.exec(e)){let s;const o=r[1],a=r[2];switch(o){case"rgb":case"rgba":if(s=/^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*(\d*\.?\d+)\s*)?$/.exec(a))return i(s[4]),this.setRGB(Math.min(255,parseInt(s[1],10))/255,Math.min(255,parseInt(s[2],10))/255,Math.min(255,parseInt(s[3],10))/255,n);if(s=/^\s*(\d+)\%\s*,\s*(\d+)\%\s*,\s*(\d+)\%\s*(?:,\s*(\d*\.?\d+)\s*)?$/.exec(a))return i(s[4]),this.setRGB(Math.min(100,parseInt(s[1],10))/100,Math.min(100,parseInt(s[2],10))/100,Math.min(100,parseInt(s[3],10))/100,n);break;case"hsl":case"hsla":if(s=/^\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\%\s*,\s*(\d*\.?\d+)\%\s*(?:,\s*(\d*\.?\d+)\s*)?$/.exec(a))return i(s[4]),this.setHSL(parseFloat(s[1])/360,parseFloat(s[2])/100,parseFloat(s[3])/100,n);break;default:console.warn("THREE.Color: Unknown color model "+e)}}else if(r=/^\#([A-Fa-f\d]+)$/.exec(e)){const s=r[1],o=s.length;if(o===3)return this.setRGB(parseInt(s.charAt(0),16)/15,parseInt(s.charAt(1),16)/15,parseInt(s.charAt(2),16)/15,n);if(o===6)return this.setHex(parseInt(s,16),n);console.warn("THREE.Color: Invalid hex color "+e)}else if(e&&e.length>0)return this.setColorName(e,n);return this}setColorName(e,n=Nt){const i=uE[e.toLowerCase()];return i!==void 0?this.setHex(i,n):console.warn("THREE.Color: Unknown color "+e),this}clone(){return new this.constructor(this.r,this.g,this.b)}copy(e){return this.r=e.r,this.g=e.g,this.b=e.b,this}copySRGBToLinear(e){return this.r=Eo(e.r),this.g=Eo(e.g),this.b=Eo(e.b),this}copyLinearToSRGB(e){return this.r=qf(e.r),this.g=qf(e.g),this.b=qf(e.b),this}convertSRGBToLinear(){return this.copySRGBToLinear(this),this}convertLinearToSRGB(){return this.copyLinearToSRGB(this),this}getHex(e=Nt){return st.fromWorkingColorSpace(Vt.copy(this),e),Math.round(Zt(Vt.r*255,0,255))*65536+Math.round(Zt(Vt.g*255,0,255))*256+Math.round(Zt(Vt.b*255,0,255))}getHexString(e=Nt){return("000000"+this.getHex(e).toString(16)).slice(-6)}getHSL(e,n=st.workingColorSpace){st.fromWorkingColorSpace(Vt.copy(this),n);const i=Vt.r,r=Vt.g,s=Vt.b,o=Math.max(i,r,s),a=Math.min(i,r,s);let l,c;const f=(a+o)/2;if(a===o)l=0,c=0;else{const h=o-a;switch(c=f<=.5?h/(o+a):h/(2-o-a),o){case i:l=(r-s)/h+(r<s?6:0);break;case r:l=(s-i)/h+2;break;case s:l=(i-r)/h+4;break}l/=6}return e.h=l,e.s=c,e.l=f,e}getRGB(e,n=st.workingColorSpace){return st.fromWorkingColorSpace(Vt.copy(this),n),e.r=Vt.r,e.g=Vt.g,e.b=Vt.b,e}getStyle(e=Nt){st.fromWorkingColorSpace(Vt.copy(this),e);const n=Vt.r,i=Vt.g,r=Vt.b;return e!==Nt?`color(${e} ${n.toFixed(3)} ${i.toFixed(3)} ${r.toFixed(3)})`:`rgb(${Math.round(n*255)},${Math.round(i*255)},${Math.round(r*255)})`}offsetHSL(e,n,i){return this.getHSL(Ki),this.setHSL(Ki.h+e,Ki.s+n,Ki.l+i)}add(e){return this.r+=e.r,this.g+=e.g,this.b+=e.b,this}addColors(e,n){return this.r=e.r+n.r,this.g=e.g+n.g,this.b=e.b+n.b,this}addScalar(e){return this.r+=e,this.g+=e,this.b+=e,this}sub(e){return this.r=Math.max(0,this.r-e.r),this.g=Math.max(0,this.g-e.g),this.b=Math.max(0,this.b-e.b),this}multiply(e){return this.r*=e.r,this.g*=e.g,this.b*=e.b,this}multiplyScalar(e){return this.r*=e,this.g*=e,this.b*=e,this}lerp(e,n){return this.r+=(e.r-this.r)*n,this.g+=(e.g-this.g)*n,this.b+=(e.b-this.b)*n,this}lerpColors(e,n,i){return this.r=e.r+(n.r-e.r)*i,this.g=e.g+(n.g-e.g)*i,this.b=e.b+(n.b-e.b)*i,this}lerpHSL(e,n){this.getHSL(Ki),e.getHSL(Xl);const i=$f(Ki.h,Xl.h,n),r=$f(Ki.s,Xl.s,n),s=$f(Ki.l,Xl.l,n);return this.setHSL(i,r,s),this}setFromVector3(e){return this.r=e.x,this.g=e.y,this.b=e.z,this}applyMatrix3(e){const n=this.r,i=this.g,r=this.b,s=e.elements;return this.r=s[0]*n+s[3]*i+s[6]*r,this.g=s[1]*n+s[4]*i+s[7]*r,this.b=s[2]*n+s[5]*i+s[8]*r,this}equals(e){return e.r===this.r&&e.g===this.g&&e.b===this.b}fromArray(e,n=0){return this.r=e[n],this.g=e[n+1],this.b=e[n+2],this}toArray(e=[],n=0){return e[n]=this.r,e[n+1]=this.g,e[n+2]=this.b,e}fromBufferAttribute(e,n){return this.r=e.getX(n),this.g=e.getY(n),this.b=e.getZ(n),this}toJSON(){return this.getHex()}*[Symbol.iterator](){yield this.r,yield this.g,yield this.b}}const Vt=new Ke;Ke.NAMES=uE;let nP=0;class Go extends Es{constructor(){super(),this.isMaterial=!0,Object.defineProperty(this,"id",{value:nP++}),this.uuid=sl(),this.name="",this.type="Material",this.blending=So,this.side=Cr,this.vertexColors=!1,this.opacity=1,this.transparent=!1,this.alphaHash=!1,this.blendSrc=Th,this.blendDst=Ah,this.blendEquation=Kr,this.blendSrcAlpha=null,this.blendDstAlpha=null,this.blendEquationAlpha=null,this.blendColor=new Ke(0,0,0),this.blendAlpha=0,this.depthFunc=ou,this.depthTest=!0,this.depthWrite=!0,this.stencilWriteMask=255,this.stencilFunc=jv,this.stencilRef=0,this.stencilFuncMask=255,this.stencilFail=Ls,this.stencilZFail=Ls,this.stencilZPass=Ls,this.stencilWrite=!1,this.clippingPlanes=null,this.clipIntersection=!1,this.clipShadows=!1,this.shadowSide=null,this.colorWrite=!0,this.precision=null,this.polygonOffset=!1,this.polygonOffsetFactor=0,this.polygonOffsetUnits=0,this.dithering=!1,this.alphaToCoverage=!1,this.premultipliedAlpha=!1,this.forceSinglePass=!1,this.visible=!0,this.toneMapped=!0,this.userData={},this.version=0,this._alphaTest=0}get alphaTest(){return this._alphaTest}set alphaTest(e){this._alphaTest>0!=e>0&&this.version++,this._alphaTest=e}onBuild(){}onBeforeRender(){}onBeforeCompile(){}customProgramCacheKey(){return this.onBeforeCompile.toString()}setValues(e){if(e!==void 0)for(const n in e){const i=e[n];if(i===void 0){console.warn(`THREE.Material: parameter '${n}' has value of undefined.`);continue}const r=this[n];if(r===void 0){console.warn(`THREE.Material: '${n}' is not a property of THREE.${this.type}.`);continue}r&&r.isColor?r.set(i):r&&r.isVector3&&i&&i.isVector3?r.copy(i):this[n]=i}}toJSON(e){const n=e===void 0||typeof e=="string";n&&(e={textures:{},images:{}});const i={metadata:{version:4.6,type:"Material",generator:"Material.toJSON"}};i.uuid=this.uuid,i.type=this.type,this.name!==""&&(i.name=this.name),this.color&&this.color.isColor&&(i.color=this.color.getHex()),this.roughness!==void 0&&(i.roughness=this.roughness),this.metalness!==void 0&&(i.metalness=this.metalness),this.sheen!==void 0&&(i.sheen=this.sheen),this.sheenColor&&this.sheenColor.isColor&&(i.sheenColor=this.sheenColor.getHex()),this.sheenRoughness!==void 0&&(i.sheenRoughness=this.sheenRoughness),this.emissive&&this.emissive.isColor&&(i.emissive=this.emissive.getHex()),this.emissiveIntensity&&this.emissiveIntensity!==1&&(i.emissiveIntensity=this.emissiveIntensity),this.specular&&this.specular.isColor&&(i.specular=this.specular.getHex()),this.specularIntensity!==void 0&&(i.specularIntensity=this.specularIntensity),this.specularColor&&this.specularColor.isColor&&(i.specularColor=this.specularColor.getHex()),this.shininess!==void 0&&(i.shininess=this.shininess),this.clearcoat!==void 0&&(i.clearcoat=this.clearcoat),this.clearcoatRoughness!==void 0&&(i.clearcoatRoughness=this.clearcoatRoughness),this.clearcoatMap&&this.clearcoatMap.isTexture&&(i.clearcoatMap=this.clearcoatMap.toJSON(e).uuid),this.clearcoatRoughnessMap&&this.clearcoatRoughnessMap.isTexture&&(i.clearcoatRoughnessMap=this.clearcoatRoughnessMap.toJSON(e).uuid),this.clearcoatNormalMap&&this.clearcoatNormalMap.isTexture&&(i.clearcoatNormalMap=this.clearcoatNormalMap.toJSON(e).uuid,i.clearcoatNormalScale=this.clearcoatNormalScale.toArray()),this.iridescence!==void 0&&(i.iridescence=this.iridescence),this.iridescenceIOR!==void 0&&(i.iridescenceIOR=this.iridescenceIOR),this.iridescenceThicknessRange!==void 0&&(i.iridescenceThicknessRange=this.iridescenceThicknessRange),this.iridescenceMap&&this.iridescenceMap.isTexture&&(i.iridescenceMap=this.iridescenceMap.toJSON(e).uuid),this.iridescenceThicknessMap&&this.iridescenceThicknessMap.isTexture&&(i.iridescenceThicknessMap=this.iridescenceThicknessMap.toJSON(e).uuid),this.anisotropy!==void 0&&(i.anisotropy=this.anisotropy),this.anisotropyRotation!==void 0&&(i.anisotropyRotation=this.anisotropyRotation),this.anisotropyMap&&this.anisotropyMap.isTexture&&(i.anisotropyMap=this.anisotropyMap.toJSON(e).uuid),this.map&&this.map.isTexture&&(i.map=this.map.toJSON(e).uuid),this.matcap&&this.matcap.isTexture&&(i.matcap=this.matcap.toJSON(e).uuid),this.alphaMap&&this.alphaMap.isTexture&&(i.alphaMap=this.alphaMap.toJSON(e).uuid),this.lightMap&&this.lightMap.isTexture&&(i.lightMap=this.lightMap.toJSON(e).uuid,i.lightMapIntensity=this.lightMapIntensity),this.aoMap&&this.aoMap.isTexture&&(i.aoMap=this.aoMap.toJSON(e).uuid,i.aoMapIntensity=this.aoMapIntensity),this.bumpMap&&this.bumpMap.isTexture&&(i.bumpMap=this.bumpMap.toJSON(e).uuid,i.bumpScale=this.bumpScale),this.normalMap&&this.normalMap.isTexture&&(i.normalMap=this.normalMap.toJSON(e).uuid,i.normalMapType=this.normalMapType,i.normalScale=this.normalScale.toArray()),this.displacementMap&&this.displacementMap.isTexture&&(i.displacementMap=this.displacementMap.toJSON(e).uuid,i.displacementScale=this.displacementScale,i.displacementBias=this.displacementBias),this.roughnessMap&&this.roughnessMap.isTexture&&(i.roughnessMap=this.roughnessMap.toJSON(e).uuid),this.metalnessMap&&this.metalnessMap.isTexture&&(i.metalnessMap=this.metalnessMap.toJSON(e).uuid),this.emissiveMap&&this.emissiveMap.isTexture&&(i.emissiveMap=this.emissiveMap.toJSON(e).uuid),this.specularMap&&this.specularMap.isTexture&&(i.specularMap=this.specularMap.toJSON(e).uuid),this.specularIntensityMap&&this.specularIntensityMap.isTexture&&(i.specularIntensityMap=this.specularIntensityMap.toJSON(e).uuid),this.specularColorMap&&this.specularColorMap.isTexture&&(i.specularColorMap=this.specularColorMap.toJSON(e).uuid),this.envMap&&this.envMap.isTexture&&(i.envMap=this.envMap.toJSON(e).uuid,this.combine!==void 0&&(i.combine=this.combine)),this.envMapIntensity!==void 0&&(i.envMapIntensity=this.envMapIntensity),this.reflectivity!==void 0&&(i.reflectivity=this.reflectivity),this.refractionRatio!==void 0&&(i.refractionRatio=this.refractionRatio),this.gradientMap&&this.gradientMap.isTexture&&(i.gradientMap=this.gradientMap.toJSON(e).uuid),this.transmission!==void 0&&(i.transmission=this.transmission),this.transmissionMap&&this.transmissionMap.isTexture&&(i.transmissionMap=this.transmissionMap.toJSON(e).uuid),this.thickness!==void 0&&(i.thickness=this.thickness),this.thicknessMap&&this.thicknessMap.isTexture&&(i.thicknessMap=this.thicknessMap.toJSON(e).uuid),this.attenuationDistance!==void 0&&this.attenuationDistance!==1/0&&(i.attenuationDistance=this.attenuationDistance),this.attenuationColor!==void 0&&(i.attenuationColor=this.attenuationColor.getHex()),this.size!==void 0&&(i.size=this.size),this.shadowSide!==null&&(i.shadowSide=this.shadowSide),this.sizeAttenuation!==void 0&&(i.sizeAttenuation=this.sizeAttenuation),this.blending!==So&&(i.blending=this.blending),this.side!==Cr&&(i.side=this.side),this.vertexColors===!0&&(i.vertexColors=!0),this.opacity<1&&(i.opacity=this.opacity),this.transparent===!0&&(i.transparent=!0),this.blendSrc!==Th&&(i.blendSrc=this.blendSrc),this.blendDst!==Ah&&(i.blendDst=this.blendDst),this.blendEquation!==Kr&&(i.blendEquation=this.blendEquation),this.blendSrcAlpha!==null&&(i.blendSrcAlpha=this.blendSrcAlpha),this.blendDstAlpha!==null&&(i.blendDstAlpha=this.blendDstAlpha),this.blendEquationAlpha!==null&&(i.blendEquationAlpha=this.blendEquationAlpha),this.blendColor&&this.blendColor.isColor&&(i.blendColor=this.blendColor.getHex()),this.blendAlpha!==0&&(i.blendAlpha=this.blendAlpha),this.depthFunc!==ou&&(i.depthFunc=this.depthFunc),this.depthTest===!1&&(i.depthTest=this.depthTest),this.depthWrite===!1&&(i.depthWrite=this.depthWrite),this.colorWrite===!1&&(i.colorWrite=this.colorWrite),this.stencilWriteMask!==255&&(i.stencilWriteMask=this.stencilWriteMask),this.stencilFunc!==jv&&(i.stencilFunc=this.stencilFunc),this.stencilRef!==0&&(i.stencilRef=this.stencilRef),this.stencilFuncMask!==255&&(i.stencilFuncMask=this.stencilFuncMask),this.stencilFail!==Ls&&(i.stencilFail=this.stencilFail),this.stencilZFail!==Ls&&(i.stencilZFail=this.stencilZFail),this.stencilZPass!==Ls&&(i.stencilZPass=this.stencilZPass),this.stencilWrite===!0&&(i.stencilWrite=this.stencilWrite),this.rotation!==void 0&&this.rotation!==0&&(i.rotation=this.rotation),this.polygonOffset===!0&&(i.polygonOffset=!0),this.polygonOffsetFactor!==0&&(i.polygonOffsetFactor=this.polygonOffsetFactor),this.polygonOffsetUnits!==0&&(i.polygonOffsetUnits=this.polygonOffsetUnits),this.linewidth!==void 0&&this.linewidth!==1&&(i.linewidth=this.linewidth),this.dashSize!==void 0&&(i.dashSize=this.dashSize),this.gapSize!==void 0&&(i.gapSize=this.gapSize),this.scale!==void 0&&(i.scale=this.scale),this.dithering===!0&&(i.dithering=!0),this.alphaTest>0&&(i.alphaTest=this.alphaTest),this.alphaHash===!0&&(i.alphaHash=!0),this.alphaToCoverage===!0&&(i.alphaToCoverage=!0),this.premultipliedAlpha===!0&&(i.premultipliedAlpha=!0),this.forceSinglePass===!0&&(i.forceSinglePass=!0),this.wireframe===!0&&(i.wireframe=!0),this.wireframeLinewidth>1&&(i.wireframeLinewidth=this.wireframeLinewidth),this.wireframeLinecap!=="round"&&(i.wireframeLinecap=this.wireframeLinecap),this.wireframeLinejoin!=="round"&&(i.wireframeLinejoin=this.wireframeLinejoin),this.flatShading===!0&&(i.flatShading=!0),this.visible===!1&&(i.visible=!1),this.toneMapped===!1&&(i.toneMapped=!1),this.fog===!1&&(i.fog=!1),Object.keys(this.userData).length>0&&(i.userData=this.userData);function r(s){const o=[];for(const a in s){const l=s[a];delete l.metadata,o.push(l)}return o}if(n){const s=r(e.textures),o=r(e.images);s.length>0&&(i.textures=s),o.length>0&&(i.images=o)}return i}clone(){return new this.constructor().copy(this)}copy(e){this.name=e.name,this.blending=e.blending,this.side=e.side,this.vertexColors=e.vertexColors,this.opacity=e.opacity,this.transparent=e.transparent,this.blendSrc=e.blendSrc,this.blendDst=e.blendDst,this.blendEquation=e.blendEquation,this.blendSrcAlpha=e.blendSrcAlpha,this.blendDstAlpha=e.blendDstAlpha,this.blendEquationAlpha=e.blendEquationAlpha,this.blendColor.copy(e.blendColor),this.blendAlpha=e.blendAlpha,this.depthFunc=e.depthFunc,this.depthTest=e.depthTest,this.depthWrite=e.depthWrite,this.stencilWriteMask=e.stencilWriteMask,this.stencilFunc=e.stencilFunc,this.stencilRef=e.stencilRef,this.stencilFuncMask=e.stencilFuncMask,this.stencilFail=e.stencilFail,this.stencilZFail=e.stencilZFail,this.stencilZPass=e.stencilZPass,this.stencilWrite=e.stencilWrite;const n=e.clippingPlanes;let i=null;if(n!==null){const r=n.length;i=new Array(r);for(let s=0;s!==r;++s)i[s]=n[s].clone()}return this.clippingPlanes=i,this.clipIntersection=e.clipIntersection,this.clipShadows=e.clipShadows,this.shadowSide=e.shadowSide,this.colorWrite=e.colorWrite,this.precision=e.precision,this.polygonOffset=e.polygonOffset,this.polygonOffsetFactor=e.polygonOffsetFactor,this.polygonOffsetUnits=e.polygonOffsetUnits,this.dithering=e.dithering,this.alphaTest=e.alphaTest,this.alphaHash=e.alphaHash,this.alphaToCoverage=e.alphaToCoverage,this.premultipliedAlpha=e.premultipliedAlpha,this.forceSinglePass=e.forceSinglePass,this.visible=e.visible,this.toneMapped=e.toneMapped,this.userData=JSON.parse(JSON.stringify(e.userData)),this}dispose(){this.dispatchEvent({type:"dispose"})}set needsUpdate(e){e===!0&&this.version++}}class fE extends Go{constructor(e){super(),this.isMeshBasicMaterial=!0,this.type="MeshBasicMaterial",this.color=new Ke(16777215),this.map=null,this.lightMap=null,this.lightMapIntensity=1,this.aoMap=null,this.aoMapIntensity=1,this.specularMap=null,this.alphaMap=null,this.envMap=null,this.combine=$S,this.reflectivity=1,this.refractionRatio=.98,this.wireframe=!1,this.wireframeLinewidth=1,this.wireframeLinecap="round",this.wireframeLinejoin="round",this.fog=!0,this.setValues(e)}copy(e){return super.copy(e),this.color.copy(e.color),this.map=e.map,this.lightMap=e.lightMap,this.lightMapIntensity=e.lightMapIntensity,this.aoMap=e.aoMap,this.aoMapIntensity=e.aoMapIntensity,this.specularMap=e.specularMap,this.alphaMap=e.alphaMap,this.envMap=e.envMap,this.combine=e.combine,this.reflectivity=e.reflectivity,this.refractionRatio=e.refractionRatio,this.wireframe=e.wireframe,this.wireframeLinewidth=e.wireframeLinewidth,this.wireframeLinecap=e.wireframeLinecap,this.wireframeLinejoin=e.wireframeLinejoin,this.fog=e.fog,this}}const St=new B,$l=new ze;class En{constructor(e,n,i=!1){if(Array.isArray(e))throw new TypeError("THREE.BufferAttribute: array should be a Typed Array.");this.isBufferAttribute=!0,this.name="",this.array=e,this.itemSize=n,this.count=e!==void 0?e.length/n:0,this.normalized=i,this.usage=Xv,this._updateRange={offset:0,count:-1},this.updateRanges=[],this.gpuType=cr,this.version=0}onUploadCallback(){}set needsUpdate(e){e===!0&&this.version++}get updateRange(){return console.warn("THREE.BufferAttribute: updateRange() is deprecated and will be removed in r169. Use addUpdateRange() instead."),this._updateRange}setUsage(e){return this.usage=e,this}addUpdateRange(e,n){this.updateRanges.push({start:e,count:n})}clearUpdateRanges(){this.updateRanges.length=0}copy(e){return this.name=e.name,this.array=new e.array.constructor(e.array),this.itemSize=e.itemSize,this.count=e.count,this.normalized=e.normalized,this.usage=e.usage,this.gpuType=e.gpuType,this}copyAt(e,n,i){e*=this.itemSize,i*=n.itemSize;for(let r=0,s=this.itemSize;r<s;r++)this.array[e+r]=n.array[i+r];return this}copyArray(e){return this.array.set(e),this}applyMatrix3(e){if(this.itemSize===2)for(let n=0,i=this.count;n<i;n++)$l.fromBufferAttribute(this,n),$l.applyMatrix3(e),this.setXY(n,$l.x,$l.y);else if(this.itemSize===3)for(let n=0,i=this.count;n<i;n++)St.fromBufferAttribute(this,n),St.applyMatrix3(e),this.setXYZ(n,St.x,St.y,St.z);return this}applyMatrix4(e){for(let n=0,i=this.count;n<i;n++)St.fromBufferAttribute(this,n),St.applyMatrix4(e),this.setXYZ(n,St.x,St.y,St.z);return this}applyNormalMatrix(e){for(let n=0,i=this.count;n<i;n++)St.fromBufferAttribute(this,n),St.applyNormalMatrix(e),this.setXYZ(n,St.x,St.y,St.z);return this}transformDirection(e){for(let n=0,i=this.count;n<i;n++)St.fromBufferAttribute(this,n),St.transformDirection(e),this.setXYZ(n,St.x,St.y,St.z);return this}set(e,n=0){return this.array.set(e,n),this}getComponent(e,n){let i=this.array[e*this.itemSize+n];return this.normalized&&(i=ia(i,this.array)),i}setComponent(e,n,i){return this.normalized&&(i=tn(i,this.array)),this.array[e*this.itemSize+n]=i,this}getX(e){let n=this.array[e*this.itemSize];return this.normalized&&(n=ia(n,this.array)),n}setX(e,n){return this.normalized&&(n=tn(n,this.array)),this.array[e*this.itemSize]=n,this}getY(e){let n=this.array[e*this.itemSize+1];return this.normalized&&(n=ia(n,this.array)),n}setY(e,n){return this.normalized&&(n=tn(n,this.array)),this.array[e*this.itemSize+1]=n,this}getZ(e){let n=this.array[e*this.itemSize+2];return this.normalized&&(n=ia(n,this.array)),n}setZ(e,n){return this.normalized&&(n=tn(n,this.array)),this.array[e*this.itemSize+2]=n,this}getW(e){let n=this.array[e*this.itemSize+3];return this.normalized&&(n=ia(n,this.array)),n}setW(e,n){return this.normalized&&(n=tn(n,this.array)),this.array[e*this.itemSize+3]=n,this}setXY(e,n,i){return e*=this.itemSize,this.normalized&&(n=tn(n,this.array),i=tn(i,this.array)),this.array[e+0]=n,this.array[e+1]=i,this}setXYZ(e,n,i,r){return e*=this.itemSize,this.normalized&&(n=tn(n,this.array),i=tn(i,this.array),r=tn(r,this.array)),this.array[e+0]=n,this.array[e+1]=i,this.array[e+2]=r,this}setXYZW(e,n,i,r,s){return e*=this.itemSize,this.normalized&&(n=tn(n,this.array),i=tn(i,this.array),r=tn(r,this.array),s=tn(s,this.array)),this.array[e+0]=n,this.array[e+1]=i,this.array[e+2]=r,this.array[e+3]=s,this}onUpload(e){return this.onUploadCallback=e,this}clone(){return new this.constructor(this.array,this.itemSize).copy(this)}toJSON(){const e={itemSize:this.itemSize,type:this.array.constructor.name,array:Array.from(this.array),normalized:this.normalized};return this.name!==""&&(e.name=this.name),this.usage!==Xv&&(e.usage=this.usage),e}}class dE extends En{constructor(e,n,i){super(new Uint16Array(e),n,i)}}class hE extends En{constructor(e,n,i){super(new Uint32Array(e),n,i)}}class Zn extends En{constructor(e,n,i){super(new Float32Array(e),n,i)}}let iP=0;const bn=new Mt,ld=new Ut,Bs=new B,gn=new ol,aa=new ol,Pt=new B;class Jn extends Es{constructor(){super(),this.isBufferGeometry=!0,Object.defineProperty(this,"id",{value:iP++}),this.uuid=sl(),this.name="",this.type="BufferGeometry",this.index=null,this.attributes={},this.morphAttributes={},this.morphTargetsRelative=!1,this.groups=[],this.boundingBox=null,this.boundingSphere=null,this.drawRange={start:0,count:1/0},this.userData={}}getIndex(){return this.index}setIndex(e){return Array.isArray(e)?this.index=new(sE(e)?hE:dE)(e,1):this.index=e,this}getAttribute(e){return this.attributes[e]}setAttribute(e,n){return this.attributes[e]=n,this}deleteAttribute(e){return delete this.attributes[e],this}hasAttribute(e){return this.attributes[e]!==void 0}addGroup(e,n,i=0){this.groups.push({start:e,count:n,materialIndex:i})}clearGroups(){this.groups=[]}setDrawRange(e,n){this.drawRange.start=e,this.drawRange.count=n}applyMatrix4(e){const n=this.attributes.position;n!==void 0&&(n.applyMatrix4(e),n.needsUpdate=!0);const i=this.attributes.normal;if(i!==void 0){const s=new Ye().getNormalMatrix(e);i.applyNormalMatrix(s),i.needsUpdate=!0}const r=this.attributes.tangent;return r!==void 0&&(r.transformDirection(e),r.needsUpdate=!0),this.boundingBox!==null&&this.computeBoundingBox(),this.boundingSphere!==null&&this.computeBoundingSphere(),this}applyQuaternion(e){return bn.makeRotationFromQuaternion(e),this.applyMatrix4(bn),this}rotateX(e){return bn.makeRotationX(e),this.applyMatrix4(bn),this}rotateY(e){return bn.makeRotationY(e),this.applyMatrix4(bn),this}rotateZ(e){return bn.makeRotationZ(e),this.applyMatrix4(bn),this}translate(e,n,i){return bn.makeTranslation(e,n,i),this.applyMatrix4(bn),this}scale(e,n,i){return bn.makeScale(e,n,i),this.applyMatrix4(bn),this}lookAt(e){return ld.lookAt(e),ld.updateMatrix(),this.applyMatrix4(ld.matrix),this}center(){return this.computeBoundingBox(),this.boundingBox.getCenter(Bs).negate(),this.translate(Bs.x,Bs.y,Bs.z),this}setFromPoints(e){const n=[];for(let i=0,r=e.length;i<r;i++){const s=e[i];n.push(s.x,s.y,s.z||0)}return this.setAttribute("position",new Zn(n,3)),this}computeBoundingBox(){this.boundingBox===null&&(this.boundingBox=new ol);const e=this.attributes.position,n=this.morphAttributes.position;if(e&&e.isGLBufferAttribute){console.error('THREE.BufferGeometry.computeBoundingBox(): GLBufferAttribute requires a manual bounding box. Alternatively set "mesh.frustumCulled" to "false".',this),this.boundingBox.set(new B(-1/0,-1/0,-1/0),new B(1/0,1/0,1/0));return}if(e!==void 0){if(this.boundingBox.setFromBufferAttribute(e),n)for(let i=0,r=n.length;i<r;i++){const s=n[i];gn.setFromBufferAttribute(s),this.morphTargetsRelative?(Pt.addVectors(this.boundingBox.min,gn.min),this.boundingBox.expandByPoint(Pt),Pt.addVectors(this.boundingBox.max,gn.max),this.boundingBox.expandByPoint(Pt)):(this.boundingBox.expandByPoint(gn.min),this.boundingBox.expandByPoint(gn.max))}}else this.boundingBox.makeEmpty();(isNaN(this.boundingBox.min.x)||isNaN(this.boundingBox.min.y)||isNaN(this.boundingBox.min.z))&&console.error('THREE.BufferGeometry.computeBoundingBox(): Computed min/max have NaN values. The "position" attribute is likely to have NaN values.',this)}computeBoundingSphere(){this.boundingSphere===null&&(this.boundingSphere=new Gu);const e=this.attributes.position,n=this.morphAttributes.position;if(e&&e.isGLBufferAttribute){console.error('THREE.BufferGeometry.computeBoundingSphere(): GLBufferAttribute requires a manual bounding sphere. Alternatively set "mesh.frustumCulled" to "false".',this),this.boundingSphere.set(new B,1/0);return}if(e){const i=this.boundingSphere.center;if(gn.setFromBufferAttribute(e),n)for(let s=0,o=n.length;s<o;s++){const a=n[s];aa.setFromBufferAttribute(a),this.morphTargetsRelative?(Pt.addVectors(gn.min,aa.min),gn.expandByPoint(Pt),Pt.addVectors(gn.max,aa.max),gn.expandByPoint(Pt)):(gn.expandByPoint(aa.min),gn.expandByPoint(aa.max))}gn.getCenter(i);let r=0;for(let s=0,o=e.count;s<o;s++)Pt.fromBufferAttribute(e,s),r=Math.max(r,i.distanceToSquared(Pt));if(n)for(let s=0,o=n.length;s<o;s++){const a=n[s],l=this.morphTargetsRelative;for(let c=0,f=a.count;c<f;c++)Pt.fromBufferAttribute(a,c),l&&(Bs.fromBufferAttribute(e,c),Pt.add(Bs)),r=Math.max(r,i.distanceToSquared(Pt))}this.boundingSphere.radius=Math.sqrt(r),isNaN(this.boundingSphere.radius)&&console.error('THREE.BufferGeometry.computeBoundingSphere(): Computed radius is NaN. The "position" attribute is likely to have NaN values.',this)}}computeTangents(){const e=this.index,n=this.attributes;if(e===null||n.position===void 0||n.normal===void 0||n.uv===void 0){console.error("THREE.BufferGeometry: .computeTangents() failed. Missing required attributes (index, position, normal or uv)");return}const i=e.array,r=n.position.array,s=n.normal.array,o=n.uv.array,a=r.length/3;this.hasAttribute("tangent")===!1&&this.setAttribute("tangent",new En(new Float32Array(4*a),4));const l=this.getAttribute("tangent").array,c=[],f=[];for(let T=0;T<a;T++)c[T]=new B,f[T]=new B;const h=new B,u=new B,p=new B,v=new ze,g=new ze,m=new ze,d=new B,x=new B;function _(T,H,F){h.fromArray(r,T*3),u.fromArray(r,H*3),p.fromArray(r,F*3),v.fromArray(o,T*2),g.fromArray(o,H*2),m.fromArray(o,F*2),u.sub(h),p.sub(h),g.sub(v),m.sub(v);const Q=1/(g.x*m.y-m.x*g.y);isFinite(Q)&&(d.copy(u).multiplyScalar(m.y).addScaledVector(p,-g.y).multiplyScalar(Q),x.copy(p).multiplyScalar(g.x).addScaledVector(u,-m.x).multiplyScalar(Q),c[T].add(d),c[H].add(d),c[F].add(d),f[T].add(x),f[H].add(x),f[F].add(x))}let S=this.groups;S.length===0&&(S=[{start:0,count:i.length}]);for(let T=0,H=S.length;T<H;++T){const F=S[T],Q=F.start,L=F.count;for(let k=Q,V=Q+L;k<V;k+=3)_(i[k+0],i[k+1],i[k+2])}const A=new B,E=new B,y=new B,D=new B;function M(T){y.fromArray(s,T*3),D.copy(y);const H=c[T];A.copy(H),A.sub(y.multiplyScalar(y.dot(H))).normalize(),E.crossVectors(D,H);const Q=E.dot(f[T])<0?-1:1;l[T*4]=A.x,l[T*4+1]=A.y,l[T*4+2]=A.z,l[T*4+3]=Q}for(let T=0,H=S.length;T<H;++T){const F=S[T],Q=F.start,L=F.count;for(let k=Q,V=Q+L;k<V;k+=3)M(i[k+0]),M(i[k+1]),M(i[k+2])}}computeVertexNormals(){const e=this.index,n=this.getAttribute("position");if(n!==void 0){let i=this.getAttribute("normal");if(i===void 0)i=new En(new Float32Array(n.count*3),3),this.setAttribute("normal",i);else for(let u=0,p=i.count;u<p;u++)i.setXYZ(u,0,0,0);const r=new B,s=new B,o=new B,a=new B,l=new B,c=new B,f=new B,h=new B;if(e)for(let u=0,p=e.count;u<p;u+=3){const v=e.getX(u+0),g=e.getX(u+1),m=e.getX(u+2);r.fromBufferAttribute(n,v),s.fromBufferAttribute(n,g),o.fromBufferAttribute(n,m),f.subVectors(o,s),h.subVectors(r,s),f.cross(h),a.fromBufferAttribute(i,v),l.fromBufferAttribute(i,g),c.fromBufferAttribute(i,m),a.add(f),l.add(f),c.add(f),i.setXYZ(v,a.x,a.y,a.z),i.setXYZ(g,l.x,l.y,l.z),i.setXYZ(m,c.x,c.y,c.z)}else for(let u=0,p=n.count;u<p;u+=3)r.fromBufferAttribute(n,u+0),s.fromBufferAttribute(n,u+1),o.fromBufferAttribute(n,u+2),f.subVectors(o,s),h.subVectors(r,s),f.cross(h),i.setXYZ(u+0,f.x,f.y,f.z),i.setXYZ(u+1,f.x,f.y,f.z),i.setXYZ(u+2,f.x,f.y,f.z);this.normalizeNormals(),i.needsUpdate=!0}}normalizeNormals(){const e=this.attributes.normal;for(let n=0,i=e.count;n<i;n++)Pt.fromBufferAttribute(e,n),Pt.normalize(),e.setXYZ(n,Pt.x,Pt.y,Pt.z)}toNonIndexed(){function e(a,l){const c=a.array,f=a.itemSize,h=a.normalized,u=new c.constructor(l.length*f);let p=0,v=0;for(let g=0,m=l.length;g<m;g++){a.isInterleavedBufferAttribute?p=l[g]*a.data.stride+a.offset:p=l[g]*f;for(let d=0;d<f;d++)u[v++]=c[p++]}return new En(u,f,h)}if(this.index===null)return console.warn("THREE.BufferGeometry.toNonIndexed(): BufferGeometry is already non-indexed."),this;const n=new Jn,i=this.index.array,r=this.attributes;for(const a in r){const l=r[a],c=e(l,i);n.setAttribute(a,c)}const s=this.morphAttributes;for(const a in s){const l=[],c=s[a];for(let f=0,h=c.length;f<h;f++){const u=c[f],p=e(u,i);l.push(p)}n.morphAttributes[a]=l}n.morphTargetsRelative=this.morphTargetsRelative;const o=this.groups;for(let a=0,l=o.length;a<l;a++){const c=o[a];n.addGroup(c.start,c.count,c.materialIndex)}return n}toJSON(){const e={metadata:{version:4.6,type:"BufferGeometry",generator:"BufferGeometry.toJSON"}};if(e.uuid=this.uuid,e.type=this.type,this.name!==""&&(e.name=this.name),Object.keys(this.userData).length>0&&(e.userData=this.userData),this.parameters!==void 0){const l=this.parameters;for(const c in l)l[c]!==void 0&&(e[c]=l[c]);return e}e.data={attributes:{}};const n=this.index;n!==null&&(e.data.index={type:n.array.constructor.name,array:Array.prototype.slice.call(n.array)});const i=this.attributes;for(const l in i){const c=i[l];e.data.attributes[l]=c.toJSON(e.data)}const r={};let s=!1;for(const l in this.morphAttributes){const c=this.morphAttributes[l],f=[];for(let h=0,u=c.length;h<u;h++){const p=c[h];f.push(p.toJSON(e.data))}f.length>0&&(r[l]=f,s=!0)}s&&(e.data.morphAttributes=r,e.data.morphTargetsRelative=this.morphTargetsRelative);const o=this.groups;o.length>0&&(e.data.groups=JSON.parse(JSON.stringify(o)));const a=this.boundingSphere;return a!==null&&(e.data.boundingSphere={center:a.center.toArray(),radius:a.radius}),e}clone(){return new this.constructor().copy(this)}copy(e){this.index=null,this.attributes={},this.morphAttributes={},this.groups=[],this.boundingBox=null,this.boundingSphere=null;const n={};this.name=e.name;const i=e.index;i!==null&&this.setIndex(i.clone(n));const r=e.attributes;for(const c in r){const f=r[c];this.setAttribute(c,f.clone(n))}const s=e.morphAttributes;for(const c in s){const f=[],h=s[c];for(let u=0,p=h.length;u<p;u++)f.push(h[u].clone(n));this.morphAttributes[c]=f}this.morphTargetsRelative=e.morphTargetsRelative;const o=e.groups;for(let c=0,f=o.length;c<f;c++){const h=o[c];this.addGroup(h.start,h.count,h.materialIndex)}const a=e.boundingBox;a!==null&&(this.boundingBox=a.clone());const l=e.boundingSphere;return l!==null&&(this.boundingSphere=l.clone()),this.drawRange.start=e.drawRange.start,this.drawRange.count=e.drawRange.count,this.userData=e.userData,this}dispose(){this.dispatchEvent({type:"dispose"})}}const o_=new Mt,Wr=new sm,Yl=new Gu,a_=new B,Hs=new B,Gs=new B,Vs=new B,cd=new B,ql=new B,Kl=new ze,Zl=new ze,Ql=new ze,l_=new B,c_=new B,u_=new B,Jl=new B,ec=new B;class Pi extends Ut{constructor(e=new Jn,n=new fE){super(),this.isMesh=!0,this.type="Mesh",this.geometry=e,this.material=n,this.updateMorphTargets()}copy(e,n){return super.copy(e,n),e.morphTargetInfluences!==void 0&&(this.morphTargetInfluences=e.morphTargetInfluences.slice()),e.morphTargetDictionary!==void 0&&(this.morphTargetDictionary=Object.assign({},e.morphTargetDictionary)),this.material=Array.isArray(e.material)?e.material.slice():e.material,this.geometry=e.geometry,this}updateMorphTargets(){const n=this.geometry.morphAttributes,i=Object.keys(n);if(i.length>0){const r=n[i[0]];if(r!==void 0){this.morphTargetInfluences=[],this.morphTargetDictionary={};for(let s=0,o=r.length;s<o;s++){const a=r[s].name||String(s);this.morphTargetInfluences.push(0),this.morphTargetDictionary[a]=s}}}}getVertexPosition(e,n){const i=this.geometry,r=i.attributes.position,s=i.morphAttributes.position,o=i.morphTargetsRelative;n.fromBufferAttribute(r,e);const a=this.morphTargetInfluences;if(s&&a){ql.set(0,0,0);for(let l=0,c=s.length;l<c;l++){const f=a[l],h=s[l];f!==0&&(cd.fromBufferAttribute(h,e),o?ql.addScaledVector(cd,f):ql.addScaledVector(cd.sub(n),f))}n.add(ql)}return n}raycast(e,n){const i=this.geometry,r=this.material,s=this.matrixWorld;r!==void 0&&(i.boundingSphere===null&&i.computeBoundingSphere(),Yl.copy(i.boundingSphere),Yl.applyMatrix4(s),Wr.copy(e.ray).recast(e.near),!(Yl.containsPoint(Wr.origin)===!1&&(Wr.intersectSphere(Yl,a_)===null||Wr.origin.distanceToSquared(a_)>(e.far-e.near)**2))&&(o_.copy(s).invert(),Wr.copy(e.ray).applyMatrix4(o_),!(i.boundingBox!==null&&Wr.intersectsBox(i.boundingBox)===!1)&&this._computeIntersections(e,n,Wr)))}_computeIntersections(e,n,i){let r;const s=this.geometry,o=this.material,a=s.index,l=s.attributes.position,c=s.attributes.uv,f=s.attributes.uv1,h=s.attributes.normal,u=s.groups,p=s.drawRange;if(a!==null)if(Array.isArray(o))for(let v=0,g=u.length;v<g;v++){const m=u[v],d=o[m.materialIndex],x=Math.max(m.start,p.start),_=Math.min(a.count,Math.min(m.start+m.count,p.start+p.count));for(let S=x,A=_;S<A;S+=3){const E=a.getX(S),y=a.getX(S+1),D=a.getX(S+2);r=tc(this,d,e,i,c,f,h,E,y,D),r&&(r.faceIndex=Math.floor(S/3),r.face.materialIndex=m.materialIndex,n.push(r))}}else{const v=Math.max(0,p.start),g=Math.min(a.count,p.start+p.count);for(let m=v,d=g;m<d;m+=3){const x=a.getX(m),_=a.getX(m+1),S=a.getX(m+2);r=tc(this,o,e,i,c,f,h,x,_,S),r&&(r.faceIndex=Math.floor(m/3),n.push(r))}}else if(l!==void 0)if(Array.isArray(o))for(let v=0,g=u.length;v<g;v++){const m=u[v],d=o[m.materialIndex],x=Math.max(m.start,p.start),_=Math.min(l.count,Math.min(m.start+m.count,p.start+p.count));for(let S=x,A=_;S<A;S+=3){const E=S,y=S+1,D=S+2;r=tc(this,d,e,i,c,f,h,E,y,D),r&&(r.faceIndex=Math.floor(S/3),r.face.materialIndex=m.materialIndex,n.push(r))}}else{const v=Math.max(0,p.start),g=Math.min(l.count,p.start+p.count);for(let m=v,d=g;m<d;m+=3){const x=m,_=m+1,S=m+2;r=tc(this,o,e,i,c,f,h,x,_,S),r&&(r.faceIndex=Math.floor(m/3),n.push(r))}}}}function rP(t,e,n,i,r,s,o,a){let l;if(e.side===hn?l=i.intersectTriangle(o,s,r,!0,a):l=i.intersectTriangle(r,s,o,e.side===Cr,a),l===null)return null;ec.copy(a),ec.applyMatrix4(t.matrixWorld);const c=n.ray.origin.distanceTo(ec);return c<n.near||c>n.far?null:{distance:c,point:ec.clone(),object:t}}function tc(t,e,n,i,r,s,o,a,l,c){t.getVertexPosition(a,Hs),t.getVertexPosition(l,Gs),t.getVertexPosition(c,Vs);const f=rP(t,e,n,i,Hs,Gs,Vs,Jl);if(f){r&&(Kl.fromBufferAttribute(r,a),Zl.fromBufferAttribute(r,l),Ql.fromBufferAttribute(r,c),f.uv=jn.getInterpolation(Jl,Hs,Gs,Vs,Kl,Zl,Ql,new ze)),s&&(Kl.fromBufferAttribute(s,a),Zl.fromBufferAttribute(s,l),Ql.fromBufferAttribute(s,c),f.uv1=jn.getInterpolation(Jl,Hs,Gs,Vs,Kl,Zl,Ql,new ze),f.uv2=f.uv1),o&&(l_.fromBufferAttribute(o,a),c_.fromBufferAttribute(o,l),u_.fromBufferAttribute(o,c),f.normal=jn.getInterpolation(Jl,Hs,Gs,Vs,l_,c_,u_,new B),f.normal.dot(i.direction)>0&&f.normal.multiplyScalar(-1));const h={a,b:l,c,normal:new B,materialIndex:0};jn.getNormal(Hs,Gs,Vs,h.normal),f.face=h}return f}class al extends Jn{constructor(e=1,n=1,i=1,r=1,s=1,o=1){super(),this.type="BoxGeometry",this.parameters={width:e,height:n,depth:i,widthSegments:r,heightSegments:s,depthSegments:o};const a=this;r=Math.floor(r),s=Math.floor(s),o=Math.floor(o);const l=[],c=[],f=[],h=[];let u=0,p=0;v("z","y","x",-1,-1,i,n,e,o,s,0),v("z","y","x",1,-1,i,n,-e,o,s,1),v("x","z","y",1,1,e,i,n,r,o,2),v("x","z","y",1,-1,e,i,-n,r,o,3),v("x","y","z",1,-1,e,n,i,r,s,4),v("x","y","z",-1,-1,e,n,-i,r,s,5),this.setIndex(l),this.setAttribute("position",new Zn(c,3)),this.setAttribute("normal",new Zn(f,3)),this.setAttribute("uv",new Zn(h,2));function v(g,m,d,x,_,S,A,E,y,D,M){const T=S/y,H=A/D,F=S/2,Q=A/2,L=E/2,k=y+1,V=D+1;let Z=0,N=0;const z=new B;for(let W=0;W<V;W++){const ee=W*H-Q;for(let ne=0;ne<k;ne++){const O=ne*T-F;z[g]=O*x,z[m]=ee*_,z[d]=L,c.push(z.x,z.y,z.z),z[g]=0,z[m]=0,z[d]=E>0?1:-1,f.push(z.x,z.y,z.z),h.push(ne/y),h.push(1-W/D),Z+=1}}for(let W=0;W<D;W++)for(let ee=0;ee<y;ee++){const ne=u+ee+k*W,O=u+ee+k*(W+1),X=u+(ee+1)+k*(W+1),J=u+(ee+1)+k*W;l.push(ne,O,J),l.push(O,X,J),N+=6}a.addGroup(p,N,M),p+=N,u+=Z}}copy(e){return super.copy(e),this.parameters=Object.assign({},e.parameters),this}static fromJSON(e){return new al(e.width,e.height,e.depth,e.widthSegments,e.heightSegments,e.depthSegments)}}function Oo(t){const e={};for(const n in t){e[n]={};for(const i in t[n]){const r=t[n][i];r&&(r.isColor||r.isMatrix3||r.isMatrix4||r.isVector2||r.isVector3||r.isVector4||r.isTexture||r.isQuaternion)?r.isRenderTargetTexture?(console.warn("UniformsUtils: Textures of render targets cannot be cloned via cloneUniforms() or mergeUniforms()."),e[n][i]=null):e[n][i]=r.clone():Array.isArray(r)?e[n][i]=r.slice():e[n][i]=r}}return e}function Yt(t){const e={};for(let n=0;n<t.length;n++){const i=Oo(t[n]);for(const r in i)e[r]=i[r]}return e}function sP(t){const e=[];for(let n=0;n<t.length;n++)e.push(t[n].clone());return e}function pE(t){return t.getRenderTarget()===null?t.outputColorSpace:st.workingColorSpace}const oP={clone:Oo,merge:Yt};var aP=`void main() {
	gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
}`,lP=`void main() {
	gl_FragColor = vec4( 1.0, 0.0, 0.0, 1.0 );
}`;class xs extends Go{constructor(e){super(),this.isShaderMaterial=!0,this.type="ShaderMaterial",this.defines={},this.uniforms={},this.uniformsGroups=[],this.vertexShader=aP,this.fragmentShader=lP,this.linewidth=1,this.wireframe=!1,this.wireframeLinewidth=1,this.fog=!1,this.lights=!1,this.clipping=!1,this.forceSinglePass=!0,this.extensions={derivatives:!1,fragDepth:!1,drawBuffers:!1,shaderTextureLOD:!1,clipCullDistance:!1},this.defaultAttributeValues={color:[1,1,1],uv:[0,0],uv1:[0,0]},this.index0AttributeName=void 0,this.uniformsNeedUpdate=!1,this.glslVersion=null,e!==void 0&&this.setValues(e)}copy(e){return super.copy(e),this.fragmentShader=e.fragmentShader,this.vertexShader=e.vertexShader,this.uniforms=Oo(e.uniforms),this.uniformsGroups=sP(e.uniformsGroups),this.defines=Object.assign({},e.defines),this.wireframe=e.wireframe,this.wireframeLinewidth=e.wireframeLinewidth,this.fog=e.fog,this.lights=e.lights,this.clipping=e.clipping,this.extensions=Object.assign({},e.extensions),this.glslVersion=e.glslVersion,this}toJSON(e){const n=super.toJSON(e);n.glslVersion=this.glslVersion,n.uniforms={};for(const r in this.uniforms){const o=this.uniforms[r].value;o&&o.isTexture?n.uniforms[r]={type:"t",value:o.toJSON(e).uuid}:o&&o.isColor?n.uniforms[r]={type:"c",value:o.getHex()}:o&&o.isVector2?n.uniforms[r]={type:"v2",value:o.toArray()}:o&&o.isVector3?n.uniforms[r]={type:"v3",value:o.toArray()}:o&&o.isVector4?n.uniforms[r]={type:"v4",value:o.toArray()}:o&&o.isMatrix3?n.uniforms[r]={type:"m3",value:o.toArray()}:o&&o.isMatrix4?n.uniforms[r]={type:"m4",value:o.toArray()}:n.uniforms[r]={value:o}}Object.keys(this.defines).length>0&&(n.defines=this.defines),n.vertexShader=this.vertexShader,n.fragmentShader=this.fragmentShader,n.lights=this.lights,n.clipping=this.clipping;const i={};for(const r in this.extensions)this.extensions[r]===!0&&(i[r]=!0);return Object.keys(i).length>0&&(n.extensions=i),n}}class mE extends Ut{constructor(){super(),this.isCamera=!0,this.type="Camera",this.matrixWorldInverse=new Mt,this.projectionMatrix=new Mt,this.projectionMatrixInverse=new Mt,this.coordinateSystem=Ri}copy(e,n){return super.copy(e,n),this.matrixWorldInverse.copy(e.matrixWorldInverse),this.projectionMatrix.copy(e.projectionMatrix),this.projectionMatrixInverse.copy(e.projectionMatrixInverse),this.coordinateSystem=e.coordinateSystem,this}getWorldDirection(e){return super.getWorldDirection(e).negate()}updateMatrixWorld(e){super.updateMatrixWorld(e),this.matrixWorldInverse.copy(this.matrixWorld).invert()}updateWorldMatrix(e,n){super.updateWorldMatrix(e,n),this.matrixWorldInverse.copy(this.matrixWorld).invert()}clone(){return new this.constructor().copy(this)}}class Nn extends mE{constructor(e=50,n=1,i=.1,r=2e3){super(),this.isPerspectiveCamera=!0,this.type="PerspectiveCamera",this.fov=e,this.zoom=1,this.near=i,this.far=r,this.focus=10,this.aspect=n,this.view=null,this.filmGauge=35,this.filmOffset=0,this.updateProjectionMatrix()}copy(e,n){return super.copy(e,n),this.fov=e.fov,this.zoom=e.zoom,this.near=e.near,this.far=e.far,this.focus=e.focus,this.aspect=e.aspect,this.view=e.view===null?null:Object.assign({},e.view),this.filmGauge=e.filmGauge,this.filmOffset=e.filmOffset,this}setFocalLength(e){const n=.5*this.getFilmHeight()/e;this.fov=Nh*2*Math.atan(n),this.updateProjectionMatrix()}getFocalLength(){const e=Math.tan(Mc*.5*this.fov);return .5*this.getFilmHeight()/e}getEffectiveFOV(){return Nh*2*Math.atan(Math.tan(Mc*.5*this.fov)/this.zoom)}getFilmWidth(){return this.filmGauge*Math.min(this.aspect,1)}getFilmHeight(){return this.filmGauge/Math.max(this.aspect,1)}setViewOffset(e,n,i,r,s,o){this.aspect=e/n,this.view===null&&(this.view={enabled:!0,fullWidth:1,fullHeight:1,offsetX:0,offsetY:0,width:1,height:1}),this.view.enabled=!0,this.view.fullWidth=e,this.view.fullHeight=n,this.view.offsetX=i,this.view.offsetY=r,this.view.width=s,this.view.height=o,this.updateProjectionMatrix()}clearViewOffset(){this.view!==null&&(this.view.enabled=!1),this.updateProjectionMatrix()}updateProjectionMatrix(){const e=this.near;let n=e*Math.tan(Mc*.5*this.fov)/this.zoom,i=2*n,r=this.aspect*i,s=-.5*r;const o=this.view;if(this.view!==null&&this.view.enabled){const l=o.fullWidth,c=o.fullHeight;s+=o.offsetX*r/l,n-=o.offsetY*i/c,r*=o.width/l,i*=o.height/c}const a=this.filmOffset;a!==0&&(s+=e*a/this.getFilmWidth()),this.projectionMatrix.makePerspective(s,s+r,n,n-i,e,this.far,this.coordinateSystem),this.projectionMatrixInverse.copy(this.projectionMatrix).invert()}toJSON(e){const n=super.toJSON(e);return n.object.fov=this.fov,n.object.zoom=this.zoom,n.object.near=this.near,n.object.far=this.far,n.object.focus=this.focus,n.object.aspect=this.aspect,this.view!==null&&(n.object.view=Object.assign({},this.view)),n.object.filmGauge=this.filmGauge,n.object.filmOffset=this.filmOffset,n}}const Ws=-90,js=1;class cP extends Ut{constructor(e,n,i){super(),this.type="CubeCamera",this.renderTarget=i,this.coordinateSystem=null,this.activeMipmapLevel=0;const r=new Nn(Ws,js,e,n);r.layers=this.layers,this.add(r);const s=new Nn(Ws,js,e,n);s.layers=this.layers,this.add(s);const o=new Nn(Ws,js,e,n);o.layers=this.layers,this.add(o);const a=new Nn(Ws,js,e,n);a.layers=this.layers,this.add(a);const l=new Nn(Ws,js,e,n);l.layers=this.layers,this.add(l);const c=new Nn(Ws,js,e,n);c.layers=this.layers,this.add(c)}updateCoordinateSystem(){const e=this.coordinateSystem,n=this.children.concat(),[i,r,s,o,a,l]=n;for(const c of n)this.remove(c);if(e===Ri)i.up.set(0,1,0),i.lookAt(1,0,0),r.up.set(0,1,0),r.lookAt(-1,0,0),s.up.set(0,0,-1),s.lookAt(0,1,0),o.up.set(0,0,1),o.lookAt(0,-1,0),a.up.set(0,1,0),a.lookAt(0,0,1),l.up.set(0,1,0),l.lookAt(0,0,-1);else if(e===uu)i.up.set(0,-1,0),i.lookAt(-1,0,0),r.up.set(0,-1,0),r.lookAt(1,0,0),s.up.set(0,0,1),s.lookAt(0,1,0),o.up.set(0,0,-1),o.lookAt(0,-1,0),a.up.set(0,-1,0),a.lookAt(0,0,1),l.up.set(0,-1,0),l.lookAt(0,0,-1);else throw new Error("THREE.CubeCamera.updateCoordinateSystem(): Invalid coordinate system: "+e);for(const c of n)this.add(c),c.updateMatrixWorld()}update(e,n){this.parent===null&&this.updateMatrixWorld();const{renderTarget:i,activeMipmapLevel:r}=this;this.coordinateSystem!==e.coordinateSystem&&(this.coordinateSystem=e.coordinateSystem,this.updateCoordinateSystem());const[s,o,a,l,c,f]=this.children,h=e.getRenderTarget(),u=e.getActiveCubeFace(),p=e.getActiveMipmapLevel(),v=e.xr.enabled;e.xr.enabled=!1;const g=i.texture.generateMipmaps;i.texture.generateMipmaps=!1,e.setRenderTarget(i,0,r),e.render(n,s),e.setRenderTarget(i,1,r),e.render(n,o),e.setRenderTarget(i,2,r),e.render(n,a),e.setRenderTarget(i,3,r),e.render(n,l),e.setRenderTarget(i,4,r),e.render(n,c),i.texture.generateMipmaps=g,e.setRenderTarget(i,5,r),e.render(n,f),e.setRenderTarget(h,u,p),e.xr.enabled=v,i.texture.needsPMREMUpdate=!0}}class gE extends Sn{constructor(e,n,i,r,s,o,a,l,c,f){e=e!==void 0?e:[],n=n!==void 0?n:Do,super(e,n,i,r,s,o,a,l,c,f),this.isCubeTexture=!0,this.flipY=!1}get images(){return this.image}set images(e){this.image=e}}class uP extends _s{constructor(e=1,n={}){super(e,e,n),this.isWebGLCubeRenderTarget=!0;const i={width:e,height:e,depth:1},r=[i,i,i,i,i,i];n.encoding!==void 0&&(Aa("THREE.WebGLCubeRenderTarget: option.encoding has been replaced by option.colorSpace."),n.colorSpace=n.encoding===ls?Nt:Dn),this.texture=new gE(r,n.mapping,n.wrapS,n.wrapT,n.magFilter,n.minFilter,n.format,n.type,n.anisotropy,n.colorSpace),this.texture.isRenderTargetTexture=!0,this.texture.generateMipmaps=n.generateMipmaps!==void 0?n.generateMipmaps:!1,this.texture.minFilter=n.minFilter!==void 0?n.minFilter:Ln}fromEquirectangularTexture(e,n){this.texture.type=n.type,this.texture.colorSpace=n.colorSpace,this.texture.generateMipmaps=n.generateMipmaps,this.texture.minFilter=n.minFilter,this.texture.magFilter=n.magFilter;const i={uniforms:{tEquirect:{value:null}},vertexShader:`

				varying vec3 vWorldDirection;

				vec3 transformDirection( in vec3 dir, in mat4 matrix ) {

					return normalize( ( matrix * vec4( dir, 0.0 ) ).xyz );

				}

				void main() {

					vWorldDirection = transformDirection( position, modelMatrix );

					#include <begin_vertex>
					#include <project_vertex>

				}
			`,fragmentShader:`

				uniform sampler2D tEquirect;

				varying vec3 vWorldDirection;

				#include <common>

				void main() {

					vec3 direction = normalize( vWorldDirection );

					vec2 sampleUV = equirectUv( direction );

					gl_FragColor = texture2D( tEquirect, sampleUV );

				}
			`},r=new al(5,5,5),s=new xs({name:"CubemapFromEquirect",uniforms:Oo(i.uniforms),vertexShader:i.vertexShader,fragmentShader:i.fragmentShader,side:hn,blending:yr});s.uniforms.tEquirect.value=n;const o=new Pi(r,s),a=n.minFilter;return n.minFilter===qa&&(n.minFilter=Ln),new cP(1,10,this).update(e,o),n.minFilter=a,o.geometry.dispose(),o.material.dispose(),this}clear(e,n,i,r){const s=e.getRenderTarget();for(let o=0;o<6;o++)e.setRenderTarget(this,o),e.clear(n,i,r);e.setRenderTarget(s)}}const ud=new B,fP=new B,dP=new Ye;class tr{constructor(e=new B(1,0,0),n=0){this.isPlane=!0,this.normal=e,this.constant=n}set(e,n){return this.normal.copy(e),this.constant=n,this}setComponents(e,n,i,r){return this.normal.set(e,n,i),this.constant=r,this}setFromNormalAndCoplanarPoint(e,n){return this.normal.copy(e),this.constant=-n.dot(this.normal),this}setFromCoplanarPoints(e,n,i){const r=ud.subVectors(i,n).cross(fP.subVectors(e,n)).normalize();return this.setFromNormalAndCoplanarPoint(r,e),this}copy(e){return this.normal.copy(e.normal),this.constant=e.constant,this}normalize(){const e=1/this.normal.length();return this.normal.multiplyScalar(e),this.constant*=e,this}negate(){return this.constant*=-1,this.normal.negate(),this}distanceToPoint(e){return this.normal.dot(e)+this.constant}distanceToSphere(e){return this.distanceToPoint(e.center)-e.radius}projectPoint(e,n){return n.copy(e).addScaledVector(this.normal,-this.distanceToPoint(e))}intersectLine(e,n){const i=e.delta(ud),r=this.normal.dot(i);if(r===0)return this.distanceToPoint(e.start)===0?n.copy(e.start):null;const s=-(e.start.dot(this.normal)+this.constant)/r;return s<0||s>1?null:n.copy(e.start).addScaledVector(i,s)}intersectsLine(e){const n=this.distanceToPoint(e.start),i=this.distanceToPoint(e.end);return n<0&&i>0||i<0&&n>0}intersectsBox(e){return e.intersectsPlane(this)}intersectsSphere(e){return e.intersectsPlane(this)}coplanarPoint(e){return e.copy(this.normal).multiplyScalar(-this.constant)}applyMatrix4(e,n){const i=n||dP.getNormalMatrix(e),r=this.coplanarPoint(ud).applyMatrix4(e),s=this.normal.applyMatrix3(i).normalize();return this.constant=-r.dot(s),this}translate(e){return this.constant-=e.dot(this.normal),this}equals(e){return e.normal.equals(this.normal)&&e.constant===this.constant}clone(){return new this.constructor().copy(this)}}const jr=new Gu,nc=new B;class om{constructor(e=new tr,n=new tr,i=new tr,r=new tr,s=new tr,o=new tr){this.planes=[e,n,i,r,s,o]}set(e,n,i,r,s,o){const a=this.planes;return a[0].copy(e),a[1].copy(n),a[2].copy(i),a[3].copy(r),a[4].copy(s),a[5].copy(o),this}copy(e){const n=this.planes;for(let i=0;i<6;i++)n[i].copy(e.planes[i]);return this}setFromProjectionMatrix(e,n=Ri){const i=this.planes,r=e.elements,s=r[0],o=r[1],a=r[2],l=r[3],c=r[4],f=r[5],h=r[6],u=r[7],p=r[8],v=r[9],g=r[10],m=r[11],d=r[12],x=r[13],_=r[14],S=r[15];if(i[0].setComponents(l-s,u-c,m-p,S-d).normalize(),i[1].setComponents(l+s,u+c,m+p,S+d).normalize(),i[2].setComponents(l+o,u+f,m+v,S+x).normalize(),i[3].setComponents(l-o,u-f,m-v,S-x).normalize(),i[4].setComponents(l-a,u-h,m-g,S-_).normalize(),n===Ri)i[5].setComponents(l+a,u+h,m+g,S+_).normalize();else if(n===uu)i[5].setComponents(a,h,g,_).normalize();else throw new Error("THREE.Frustum.setFromProjectionMatrix(): Invalid coordinate system: "+n);return this}intersectsObject(e){if(e.boundingSphere!==void 0)e.boundingSphere===null&&e.computeBoundingSphere(),jr.copy(e.boundingSphere).applyMatrix4(e.matrixWorld);else{const n=e.geometry;n.boundingSphere===null&&n.computeBoundingSphere(),jr.copy(n.boundingSphere).applyMatrix4(e.matrixWorld)}return this.intersectsSphere(jr)}intersectsSprite(e){return jr.center.set(0,0,0),jr.radius=.7071067811865476,jr.applyMatrix4(e.matrixWorld),this.intersectsSphere(jr)}intersectsSphere(e){const n=this.planes,i=e.center,r=-e.radius;for(let s=0;s<6;s++)if(n[s].distanceToPoint(i)<r)return!1;return!0}intersectsBox(e){const n=this.planes;for(let i=0;i<6;i++){const r=n[i];if(nc.x=r.normal.x>0?e.max.x:e.min.x,nc.y=r.normal.y>0?e.max.y:e.min.y,nc.z=r.normal.z>0?e.max.z:e.min.z,r.distanceToPoint(nc)<0)return!1}return!0}containsPoint(e){const n=this.planes;for(let i=0;i<6;i++)if(n[i].distanceToPoint(e)<0)return!1;return!0}clone(){return new this.constructor().copy(this)}}function vE(){let t=null,e=!1,n=null,i=null;function r(s,o){n(s,o),i=t.requestAnimationFrame(r)}return{start:function(){e!==!0&&n!==null&&(i=t.requestAnimationFrame(r),e=!0)},stop:function(){t.cancelAnimationFrame(i),e=!1},setAnimationLoop:function(s){n=s},setContext:function(s){t=s}}}function hP(t,e){const n=e.isWebGL2,i=new WeakMap;function r(c,f){const h=c.array,u=c.usage,p=h.byteLength,v=t.createBuffer();t.bindBuffer(f,v),t.bufferData(f,h,u),c.onUploadCallback();let g;if(h instanceof Float32Array)g=t.FLOAT;else if(h instanceof Uint16Array)if(c.isFloat16BufferAttribute)if(n)g=t.HALF_FLOAT;else throw new Error("THREE.WebGLAttributes: Usage of Float16BufferAttribute requires WebGL2.");else g=t.UNSIGNED_SHORT;else if(h instanceof Int16Array)g=t.SHORT;else if(h instanceof Uint32Array)g=t.UNSIGNED_INT;else if(h instanceof Int32Array)g=t.INT;else if(h instanceof Int8Array)g=t.BYTE;else if(h instanceof Uint8Array)g=t.UNSIGNED_BYTE;else if(h instanceof Uint8ClampedArray)g=t.UNSIGNED_BYTE;else throw new Error("THREE.WebGLAttributes: Unsupported buffer data format: "+h);return{buffer:v,type:g,bytesPerElement:h.BYTES_PER_ELEMENT,version:c.version,size:p}}function s(c,f,h){const u=f.array,p=f._updateRange,v=f.updateRanges;if(t.bindBuffer(h,c),p.count===-1&&v.length===0&&t.bufferSubData(h,0,u),v.length!==0){for(let g=0,m=v.length;g<m;g++){const d=v[g];n?t.bufferSubData(h,d.start*u.BYTES_PER_ELEMENT,u,d.start,d.count):t.bufferSubData(h,d.start*u.BYTES_PER_ELEMENT,u.subarray(d.start,d.start+d.count))}f.clearUpdateRanges()}p.count!==-1&&(n?t.bufferSubData(h,p.offset*u.BYTES_PER_ELEMENT,u,p.offset,p.count):t.bufferSubData(h,p.offset*u.BYTES_PER_ELEMENT,u.subarray(p.offset,p.offset+p.count)),p.count=-1),f.onUploadCallback()}function o(c){return c.isInterleavedBufferAttribute&&(c=c.data),i.get(c)}function a(c){c.isInterleavedBufferAttribute&&(c=c.data);const f=i.get(c);f&&(t.deleteBuffer(f.buffer),i.delete(c))}function l(c,f){if(c.isGLBufferAttribute){const u=i.get(c);(!u||u.version<c.version)&&i.set(c,{buffer:c.buffer,type:c.type,bytesPerElement:c.elementSize,version:c.version});return}c.isInterleavedBufferAttribute&&(c=c.data);const h=i.get(c);if(h===void 0)i.set(c,r(c,f));else if(h.version<c.version){if(h.size!==c.array.byteLength)throw new Error("THREE.WebGLAttributes: The size of the buffer attribute's array buffer does not match the original size. Resizing buffer attributes is not supported.");s(h.buffer,c,f),h.version=c.version}}return{get:o,remove:a,update:l}}class am extends Jn{constructor(e=1,n=1,i=1,r=1){super(),this.type="PlaneGeometry",this.parameters={width:e,height:n,widthSegments:i,heightSegments:r};const s=e/2,o=n/2,a=Math.floor(i),l=Math.floor(r),c=a+1,f=l+1,h=e/a,u=n/l,p=[],v=[],g=[],m=[];for(let d=0;d<f;d++){const x=d*u-o;for(let _=0;_<c;_++){const S=_*h-s;v.push(S,-x,0),g.push(0,0,1),m.push(_/a),m.push(1-d/l)}}for(let d=0;d<l;d++)for(let x=0;x<a;x++){const _=x+c*d,S=x+c*(d+1),A=x+1+c*(d+1),E=x+1+c*d;p.push(_,S,E),p.push(S,A,E)}this.setIndex(p),this.setAttribute("position",new Zn(v,3)),this.setAttribute("normal",new Zn(g,3)),this.setAttribute("uv",new Zn(m,2))}copy(e){return super.copy(e),this.parameters=Object.assign({},e.parameters),this}static fromJSON(e){return new am(e.width,e.height,e.widthSegments,e.heightSegments)}}var pP=`#ifdef USE_ALPHAHASH
	if ( diffuseColor.a < getAlphaHashThreshold( vPosition ) ) discard;
#endif`,mP=`#ifdef USE_ALPHAHASH
	const float ALPHA_HASH_SCALE = 0.05;
	float hash2D( vec2 value ) {
		return fract( 1.0e4 * sin( 17.0 * value.x + 0.1 * value.y ) * ( 0.1 + abs( sin( 13.0 * value.y + value.x ) ) ) );
	}
	float hash3D( vec3 value ) {
		return hash2D( vec2( hash2D( value.xy ), value.z ) );
	}
	float getAlphaHashThreshold( vec3 position ) {
		float maxDeriv = max(
			length( dFdx( position.xyz ) ),
			length( dFdy( position.xyz ) )
		);
		float pixScale = 1.0 / ( ALPHA_HASH_SCALE * maxDeriv );
		vec2 pixScales = vec2(
			exp2( floor( log2( pixScale ) ) ),
			exp2( ceil( log2( pixScale ) ) )
		);
		vec2 alpha = vec2(
			hash3D( floor( pixScales.x * position.xyz ) ),
			hash3D( floor( pixScales.y * position.xyz ) )
		);
		float lerpFactor = fract( log2( pixScale ) );
		float x = ( 1.0 - lerpFactor ) * alpha.x + lerpFactor * alpha.y;
		float a = min( lerpFactor, 1.0 - lerpFactor );
		vec3 cases = vec3(
			x * x / ( 2.0 * a * ( 1.0 - a ) ),
			( x - 0.5 * a ) / ( 1.0 - a ),
			1.0 - ( ( 1.0 - x ) * ( 1.0 - x ) / ( 2.0 * a * ( 1.0 - a ) ) )
		);
		float threshold = ( x < ( 1.0 - a ) )
			? ( ( x < a ) ? cases.x : cases.y )
			: cases.z;
		return clamp( threshold , 1.0e-6, 1.0 );
	}
#endif`,gP=`#ifdef USE_ALPHAMAP
	diffuseColor.a *= texture2D( alphaMap, vAlphaMapUv ).g;
#endif`,vP=`#ifdef USE_ALPHAMAP
	uniform sampler2D alphaMap;
#endif`,_P=`#ifdef USE_ALPHATEST
	if ( diffuseColor.a < alphaTest ) discard;
#endif`,xP=`#ifdef USE_ALPHATEST
	uniform float alphaTest;
#endif`,yP=`#ifdef USE_AOMAP
	float ambientOcclusion = ( texture2D( aoMap, vAoMapUv ).r - 1.0 ) * aoMapIntensity + 1.0;
	reflectedLight.indirectDiffuse *= ambientOcclusion;
	#if defined( USE_CLEARCOAT ) 
		clearcoatSpecularIndirect *= ambientOcclusion;
	#endif
	#if defined( USE_SHEEN ) 
		sheenSpecularIndirect *= ambientOcclusion;
	#endif
	#if defined( USE_ENVMAP ) && defined( STANDARD )
		float dotNV = saturate( dot( geometryNormal, geometryViewDir ) );
		reflectedLight.indirectSpecular *= computeSpecularOcclusion( dotNV, ambientOcclusion, material.roughness );
	#endif
#endif`,SP=`#ifdef USE_AOMAP
	uniform sampler2D aoMap;
	uniform float aoMapIntensity;
#endif`,EP=`#ifdef USE_BATCHING
	attribute float batchId;
	uniform highp sampler2D batchingTexture;
	mat4 getBatchingMatrix( const in float i ) {
		int size = textureSize( batchingTexture, 0 ).x;
		int j = int( i ) * 4;
		int x = j % size;
		int y = j / size;
		vec4 v1 = texelFetch( batchingTexture, ivec2( x, y ), 0 );
		vec4 v2 = texelFetch( batchingTexture, ivec2( x + 1, y ), 0 );
		vec4 v3 = texelFetch( batchingTexture, ivec2( x + 2, y ), 0 );
		vec4 v4 = texelFetch( batchingTexture, ivec2( x + 3, y ), 0 );
		return mat4( v1, v2, v3, v4 );
	}
#endif`,MP=`#ifdef USE_BATCHING
	mat4 batchingMatrix = getBatchingMatrix( batchId );
#endif`,wP=`vec3 transformed = vec3( position );
#ifdef USE_ALPHAHASH
	vPosition = vec3( position );
#endif`,TP=`vec3 objectNormal = vec3( normal );
#ifdef USE_TANGENT
	vec3 objectTangent = vec3( tangent.xyz );
#endif`,AP=`float G_BlinnPhong_Implicit( ) {
	return 0.25;
}
float D_BlinnPhong( const in float shininess, const in float dotNH ) {
	return RECIPROCAL_PI * ( shininess * 0.5 + 1.0 ) * pow( dotNH, shininess );
}
vec3 BRDF_BlinnPhong( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, const in vec3 specularColor, const in float shininess ) {
	vec3 halfDir = normalize( lightDir + viewDir );
	float dotNH = saturate( dot( normal, halfDir ) );
	float dotVH = saturate( dot( viewDir, halfDir ) );
	vec3 F = F_Schlick( specularColor, 1.0, dotVH );
	float G = G_BlinnPhong_Implicit( );
	float D = D_BlinnPhong( shininess, dotNH );
	return F * ( G * D );
} // validated`,bP=`#ifdef USE_IRIDESCENCE
	const mat3 XYZ_TO_REC709 = mat3(
		 3.2404542, -0.9692660,  0.0556434,
		-1.5371385,  1.8760108, -0.2040259,
		-0.4985314,  0.0415560,  1.0572252
	);
	vec3 Fresnel0ToIor( vec3 fresnel0 ) {
		vec3 sqrtF0 = sqrt( fresnel0 );
		return ( vec3( 1.0 ) + sqrtF0 ) / ( vec3( 1.0 ) - sqrtF0 );
	}
	vec3 IorToFresnel0( vec3 transmittedIor, float incidentIor ) {
		return pow2( ( transmittedIor - vec3( incidentIor ) ) / ( transmittedIor + vec3( incidentIor ) ) );
	}
	float IorToFresnel0( float transmittedIor, float incidentIor ) {
		return pow2( ( transmittedIor - incidentIor ) / ( transmittedIor + incidentIor ));
	}
	vec3 evalSensitivity( float OPD, vec3 shift ) {
		float phase = 2.0 * PI * OPD * 1.0e-9;
		vec3 val = vec3( 5.4856e-13, 4.4201e-13, 5.2481e-13 );
		vec3 pos = vec3( 1.6810e+06, 1.7953e+06, 2.2084e+06 );
		vec3 var = vec3( 4.3278e+09, 9.3046e+09, 6.6121e+09 );
		vec3 xyz = val * sqrt( 2.0 * PI * var ) * cos( pos * phase + shift ) * exp( - pow2( phase ) * var );
		xyz.x += 9.7470e-14 * sqrt( 2.0 * PI * 4.5282e+09 ) * cos( 2.2399e+06 * phase + shift[ 0 ] ) * exp( - 4.5282e+09 * pow2( phase ) );
		xyz /= 1.0685e-7;
		vec3 rgb = XYZ_TO_REC709 * xyz;
		return rgb;
	}
	vec3 evalIridescence( float outsideIOR, float eta2, float cosTheta1, float thinFilmThickness, vec3 baseF0 ) {
		vec3 I;
		float iridescenceIOR = mix( outsideIOR, eta2, smoothstep( 0.0, 0.03, thinFilmThickness ) );
		float sinTheta2Sq = pow2( outsideIOR / iridescenceIOR ) * ( 1.0 - pow2( cosTheta1 ) );
		float cosTheta2Sq = 1.0 - sinTheta2Sq;
		if ( cosTheta2Sq < 0.0 ) {
			return vec3( 1.0 );
		}
		float cosTheta2 = sqrt( cosTheta2Sq );
		float R0 = IorToFresnel0( iridescenceIOR, outsideIOR );
		float R12 = F_Schlick( R0, 1.0, cosTheta1 );
		float T121 = 1.0 - R12;
		float phi12 = 0.0;
		if ( iridescenceIOR < outsideIOR ) phi12 = PI;
		float phi21 = PI - phi12;
		vec3 baseIOR = Fresnel0ToIor( clamp( baseF0, 0.0, 0.9999 ) );		vec3 R1 = IorToFresnel0( baseIOR, iridescenceIOR );
		vec3 R23 = F_Schlick( R1, 1.0, cosTheta2 );
		vec3 phi23 = vec3( 0.0 );
		if ( baseIOR[ 0 ] < iridescenceIOR ) phi23[ 0 ] = PI;
		if ( baseIOR[ 1 ] < iridescenceIOR ) phi23[ 1 ] = PI;
		if ( baseIOR[ 2 ] < iridescenceIOR ) phi23[ 2 ] = PI;
		float OPD = 2.0 * iridescenceIOR * thinFilmThickness * cosTheta2;
		vec3 phi = vec3( phi21 ) + phi23;
		vec3 R123 = clamp( R12 * R23, 1e-5, 0.9999 );
		vec3 r123 = sqrt( R123 );
		vec3 Rs = pow2( T121 ) * R23 / ( vec3( 1.0 ) - R123 );
		vec3 C0 = R12 + Rs;
		I = C0;
		vec3 Cm = Rs - T121;
		for ( int m = 1; m <= 2; ++ m ) {
			Cm *= r123;
			vec3 Sm = 2.0 * evalSensitivity( float( m ) * OPD, float( m ) * phi );
			I += Cm * Sm;
		}
		return max( I, vec3( 0.0 ) );
	}
#endif`,CP=`#ifdef USE_BUMPMAP
	uniform sampler2D bumpMap;
	uniform float bumpScale;
	vec2 dHdxy_fwd() {
		vec2 dSTdx = dFdx( vBumpMapUv );
		vec2 dSTdy = dFdy( vBumpMapUv );
		float Hll = bumpScale * texture2D( bumpMap, vBumpMapUv ).x;
		float dBx = bumpScale * texture2D( bumpMap, vBumpMapUv + dSTdx ).x - Hll;
		float dBy = bumpScale * texture2D( bumpMap, vBumpMapUv + dSTdy ).x - Hll;
		return vec2( dBx, dBy );
	}
	vec3 perturbNormalArb( vec3 surf_pos, vec3 surf_norm, vec2 dHdxy, float faceDirection ) {
		vec3 vSigmaX = normalize( dFdx( surf_pos.xyz ) );
		vec3 vSigmaY = normalize( dFdy( surf_pos.xyz ) );
		vec3 vN = surf_norm;
		vec3 R1 = cross( vSigmaY, vN );
		vec3 R2 = cross( vN, vSigmaX );
		float fDet = dot( vSigmaX, R1 ) * faceDirection;
		vec3 vGrad = sign( fDet ) * ( dHdxy.x * R1 + dHdxy.y * R2 );
		return normalize( abs( fDet ) * surf_norm - vGrad );
	}
#endif`,RP=`#if NUM_CLIPPING_PLANES > 0
	vec4 plane;
	#pragma unroll_loop_start
	for ( int i = 0; i < UNION_CLIPPING_PLANES; i ++ ) {
		plane = clippingPlanes[ i ];
		if ( dot( vClipPosition, plane.xyz ) > plane.w ) discard;
	}
	#pragma unroll_loop_end
	#if UNION_CLIPPING_PLANES < NUM_CLIPPING_PLANES
		bool clipped = true;
		#pragma unroll_loop_start
		for ( int i = UNION_CLIPPING_PLANES; i < NUM_CLIPPING_PLANES; i ++ ) {
			plane = clippingPlanes[ i ];
			clipped = ( dot( vClipPosition, plane.xyz ) > plane.w ) && clipped;
		}
		#pragma unroll_loop_end
		if ( clipped ) discard;
	#endif
#endif`,PP=`#if NUM_CLIPPING_PLANES > 0
	varying vec3 vClipPosition;
	uniform vec4 clippingPlanes[ NUM_CLIPPING_PLANES ];
#endif`,LP=`#if NUM_CLIPPING_PLANES > 0
	varying vec3 vClipPosition;
#endif`,NP=`#if NUM_CLIPPING_PLANES > 0
	vClipPosition = - mvPosition.xyz;
#endif`,DP=`#if defined( USE_COLOR_ALPHA )
	diffuseColor *= vColor;
#elif defined( USE_COLOR )
	diffuseColor.rgb *= vColor;
#endif`,IP=`#if defined( USE_COLOR_ALPHA )
	varying vec4 vColor;
#elif defined( USE_COLOR )
	varying vec3 vColor;
#endif`,UP=`#if defined( USE_COLOR_ALPHA )
	varying vec4 vColor;
#elif defined( USE_COLOR ) || defined( USE_INSTANCING_COLOR )
	varying vec3 vColor;
#endif`,OP=`#if defined( USE_COLOR_ALPHA )
	vColor = vec4( 1.0 );
#elif defined( USE_COLOR ) || defined( USE_INSTANCING_COLOR )
	vColor = vec3( 1.0 );
#endif
#ifdef USE_COLOR
	vColor *= color;
#endif
#ifdef USE_INSTANCING_COLOR
	vColor.xyz *= instanceColor.xyz;
#endif`,FP=`#define PI 3.141592653589793
#define PI2 6.283185307179586
#define PI_HALF 1.5707963267948966
#define RECIPROCAL_PI 0.3183098861837907
#define RECIPROCAL_PI2 0.15915494309189535
#define EPSILON 1e-6
#ifndef saturate
#define saturate( a ) clamp( a, 0.0, 1.0 )
#endif
#define whiteComplement( a ) ( 1.0 - saturate( a ) )
float pow2( const in float x ) { return x*x; }
vec3 pow2( const in vec3 x ) { return x*x; }
float pow3( const in float x ) { return x*x*x; }
float pow4( const in float x ) { float x2 = x*x; return x2*x2; }
float max3( const in vec3 v ) { return max( max( v.x, v.y ), v.z ); }
float average( const in vec3 v ) { return dot( v, vec3( 0.3333333 ) ); }
highp float rand( const in vec2 uv ) {
	const highp float a = 12.9898, b = 78.233, c = 43758.5453;
	highp float dt = dot( uv.xy, vec2( a,b ) ), sn = mod( dt, PI );
	return fract( sin( sn ) * c );
}
#ifdef HIGH_PRECISION
	float precisionSafeLength( vec3 v ) { return length( v ); }
#else
	float precisionSafeLength( vec3 v ) {
		float maxComponent = max3( abs( v ) );
		return length( v / maxComponent ) * maxComponent;
	}
#endif
struct IncidentLight {
	vec3 color;
	vec3 direction;
	bool visible;
};
struct ReflectedLight {
	vec3 directDiffuse;
	vec3 directSpecular;
	vec3 indirectDiffuse;
	vec3 indirectSpecular;
};
#ifdef USE_ALPHAHASH
	varying vec3 vPosition;
#endif
vec3 transformDirection( in vec3 dir, in mat4 matrix ) {
	return normalize( ( matrix * vec4( dir, 0.0 ) ).xyz );
}
vec3 inverseTransformDirection( in vec3 dir, in mat4 matrix ) {
	return normalize( ( vec4( dir, 0.0 ) * matrix ).xyz );
}
mat3 transposeMat3( const in mat3 m ) {
	mat3 tmp;
	tmp[ 0 ] = vec3( m[ 0 ].x, m[ 1 ].x, m[ 2 ].x );
	tmp[ 1 ] = vec3( m[ 0 ].y, m[ 1 ].y, m[ 2 ].y );
	tmp[ 2 ] = vec3( m[ 0 ].z, m[ 1 ].z, m[ 2 ].z );
	return tmp;
}
float luminance( const in vec3 rgb ) {
	const vec3 weights = vec3( 0.2126729, 0.7151522, 0.0721750 );
	return dot( weights, rgb );
}
bool isPerspectiveMatrix( mat4 m ) {
	return m[ 2 ][ 3 ] == - 1.0;
}
vec2 equirectUv( in vec3 dir ) {
	float u = atan( dir.z, dir.x ) * RECIPROCAL_PI2 + 0.5;
	float v = asin( clamp( dir.y, - 1.0, 1.0 ) ) * RECIPROCAL_PI + 0.5;
	return vec2( u, v );
}
vec3 BRDF_Lambert( const in vec3 diffuseColor ) {
	return RECIPROCAL_PI * diffuseColor;
}
vec3 F_Schlick( const in vec3 f0, const in float f90, const in float dotVH ) {
	float fresnel = exp2( ( - 5.55473 * dotVH - 6.98316 ) * dotVH );
	return f0 * ( 1.0 - fresnel ) + ( f90 * fresnel );
}
float F_Schlick( const in float f0, const in float f90, const in float dotVH ) {
	float fresnel = exp2( ( - 5.55473 * dotVH - 6.98316 ) * dotVH );
	return f0 * ( 1.0 - fresnel ) + ( f90 * fresnel );
} // validated`,kP=`#ifdef ENVMAP_TYPE_CUBE_UV
	#define cubeUV_minMipLevel 4.0
	#define cubeUV_minTileSize 16.0
	float getFace( vec3 direction ) {
		vec3 absDirection = abs( direction );
		float face = - 1.0;
		if ( absDirection.x > absDirection.z ) {
			if ( absDirection.x > absDirection.y )
				face = direction.x > 0.0 ? 0.0 : 3.0;
			else
				face = direction.y > 0.0 ? 1.0 : 4.0;
		} else {
			if ( absDirection.z > absDirection.y )
				face = direction.z > 0.0 ? 2.0 : 5.0;
			else
				face = direction.y > 0.0 ? 1.0 : 4.0;
		}
		return face;
	}
	vec2 getUV( vec3 direction, float face ) {
		vec2 uv;
		if ( face == 0.0 ) {
			uv = vec2( direction.z, direction.y ) / abs( direction.x );
		} else if ( face == 1.0 ) {
			uv = vec2( - direction.x, - direction.z ) / abs( direction.y );
		} else if ( face == 2.0 ) {
			uv = vec2( - direction.x, direction.y ) / abs( direction.z );
		} else if ( face == 3.0 ) {
			uv = vec2( - direction.z, direction.y ) / abs( direction.x );
		} else if ( face == 4.0 ) {
			uv = vec2( - direction.x, direction.z ) / abs( direction.y );
		} else {
			uv = vec2( direction.x, direction.y ) / abs( direction.z );
		}
		return 0.5 * ( uv + 1.0 );
	}
	vec3 bilinearCubeUV( sampler2D envMap, vec3 direction, float mipInt ) {
		float face = getFace( direction );
		float filterInt = max( cubeUV_minMipLevel - mipInt, 0.0 );
		mipInt = max( mipInt, cubeUV_minMipLevel );
		float faceSize = exp2( mipInt );
		highp vec2 uv = getUV( direction, face ) * ( faceSize - 2.0 ) + 1.0;
		if ( face > 2.0 ) {
			uv.y += faceSize;
			face -= 3.0;
		}
		uv.x += face * faceSize;
		uv.x += filterInt * 3.0 * cubeUV_minTileSize;
		uv.y += 4.0 * ( exp2( CUBEUV_MAX_MIP ) - faceSize );
		uv.x *= CUBEUV_TEXEL_WIDTH;
		uv.y *= CUBEUV_TEXEL_HEIGHT;
		#ifdef texture2DGradEXT
			return texture2DGradEXT( envMap, uv, vec2( 0.0 ), vec2( 0.0 ) ).rgb;
		#else
			return texture2D( envMap, uv ).rgb;
		#endif
	}
	#define cubeUV_r0 1.0
	#define cubeUV_m0 - 2.0
	#define cubeUV_r1 0.8
	#define cubeUV_m1 - 1.0
	#define cubeUV_r4 0.4
	#define cubeUV_m4 2.0
	#define cubeUV_r5 0.305
	#define cubeUV_m5 3.0
	#define cubeUV_r6 0.21
	#define cubeUV_m6 4.0
	float roughnessToMip( float roughness ) {
		float mip = 0.0;
		if ( roughness >= cubeUV_r1 ) {
			mip = ( cubeUV_r0 - roughness ) * ( cubeUV_m1 - cubeUV_m0 ) / ( cubeUV_r0 - cubeUV_r1 ) + cubeUV_m0;
		} else if ( roughness >= cubeUV_r4 ) {
			mip = ( cubeUV_r1 - roughness ) * ( cubeUV_m4 - cubeUV_m1 ) / ( cubeUV_r1 - cubeUV_r4 ) + cubeUV_m1;
		} else if ( roughness >= cubeUV_r5 ) {
			mip = ( cubeUV_r4 - roughness ) * ( cubeUV_m5 - cubeUV_m4 ) / ( cubeUV_r4 - cubeUV_r5 ) + cubeUV_m4;
		} else if ( roughness >= cubeUV_r6 ) {
			mip = ( cubeUV_r5 - roughness ) * ( cubeUV_m6 - cubeUV_m5 ) / ( cubeUV_r5 - cubeUV_r6 ) + cubeUV_m5;
		} else {
			mip = - 2.0 * log2( 1.16 * roughness );		}
		return mip;
	}
	vec4 textureCubeUV( sampler2D envMap, vec3 sampleDir, float roughness ) {
		float mip = clamp( roughnessToMip( roughness ), cubeUV_m0, CUBEUV_MAX_MIP );
		float mipF = fract( mip );
		float mipInt = floor( mip );
		vec3 color0 = bilinearCubeUV( envMap, sampleDir, mipInt );
		if ( mipF == 0.0 ) {
			return vec4( color0, 1.0 );
		} else {
			vec3 color1 = bilinearCubeUV( envMap, sampleDir, mipInt + 1.0 );
			return vec4( mix( color0, color1, mipF ), 1.0 );
		}
	}
#endif`,zP=`vec3 transformedNormal = objectNormal;
#ifdef USE_TANGENT
	vec3 transformedTangent = objectTangent;
#endif
#ifdef USE_BATCHING
	mat3 bm = mat3( batchingMatrix );
	transformedNormal /= vec3( dot( bm[ 0 ], bm[ 0 ] ), dot( bm[ 1 ], bm[ 1 ] ), dot( bm[ 2 ], bm[ 2 ] ) );
	transformedNormal = bm * transformedNormal;
	#ifdef USE_TANGENT
		transformedTangent = bm * transformedTangent;
	#endif
#endif
#ifdef USE_INSTANCING
	mat3 im = mat3( instanceMatrix );
	transformedNormal /= vec3( dot( im[ 0 ], im[ 0 ] ), dot( im[ 1 ], im[ 1 ] ), dot( im[ 2 ], im[ 2 ] ) );
	transformedNormal = im * transformedNormal;
	#ifdef USE_TANGENT
		transformedTangent = im * transformedTangent;
	#endif
#endif
transformedNormal = normalMatrix * transformedNormal;
#ifdef FLIP_SIDED
	transformedNormal = - transformedNormal;
#endif
#ifdef USE_TANGENT
	transformedTangent = ( modelViewMatrix * vec4( transformedTangent, 0.0 ) ).xyz;
	#ifdef FLIP_SIDED
		transformedTangent = - transformedTangent;
	#endif
#endif`,BP=`#ifdef USE_DISPLACEMENTMAP
	uniform sampler2D displacementMap;
	uniform float displacementScale;
	uniform float displacementBias;
#endif`,HP=`#ifdef USE_DISPLACEMENTMAP
	transformed += normalize( objectNormal ) * ( texture2D( displacementMap, vDisplacementMapUv ).x * displacementScale + displacementBias );
#endif`,GP=`#ifdef USE_EMISSIVEMAP
	vec4 emissiveColor = texture2D( emissiveMap, vEmissiveMapUv );
	totalEmissiveRadiance *= emissiveColor.rgb;
#endif`,VP=`#ifdef USE_EMISSIVEMAP
	uniform sampler2D emissiveMap;
#endif`,WP="gl_FragColor = linearToOutputTexel( gl_FragColor );",jP=`
const mat3 LINEAR_SRGB_TO_LINEAR_DISPLAY_P3 = mat3(
	vec3( 0.8224621, 0.177538, 0.0 ),
	vec3( 0.0331941, 0.9668058, 0.0 ),
	vec3( 0.0170827, 0.0723974, 0.9105199 )
);
const mat3 LINEAR_DISPLAY_P3_TO_LINEAR_SRGB = mat3(
	vec3( 1.2249401, - 0.2249404, 0.0 ),
	vec3( - 0.0420569, 1.0420571, 0.0 ),
	vec3( - 0.0196376, - 0.0786361, 1.0982735 )
);
vec4 LinearSRGBToLinearDisplayP3( in vec4 value ) {
	return vec4( value.rgb * LINEAR_SRGB_TO_LINEAR_DISPLAY_P3, value.a );
}
vec4 LinearDisplayP3ToLinearSRGB( in vec4 value ) {
	return vec4( value.rgb * LINEAR_DISPLAY_P3_TO_LINEAR_SRGB, value.a );
}
vec4 LinearTransferOETF( in vec4 value ) {
	return value;
}
vec4 sRGBTransferOETF( in vec4 value ) {
	return vec4( mix( pow( value.rgb, vec3( 0.41666 ) ) * 1.055 - vec3( 0.055 ), value.rgb * 12.92, vec3( lessThanEqual( value.rgb, vec3( 0.0031308 ) ) ) ), value.a );
}
vec4 LinearToLinear( in vec4 value ) {
	return value;
}
vec4 LinearTosRGB( in vec4 value ) {
	return sRGBTransferOETF( value );
}`,XP=`#ifdef USE_ENVMAP
	#ifdef ENV_WORLDPOS
		vec3 cameraToFrag;
		if ( isOrthographic ) {
			cameraToFrag = normalize( vec3( - viewMatrix[ 0 ][ 2 ], - viewMatrix[ 1 ][ 2 ], - viewMatrix[ 2 ][ 2 ] ) );
		} else {
			cameraToFrag = normalize( vWorldPosition - cameraPosition );
		}
		vec3 worldNormal = inverseTransformDirection( normal, viewMatrix );
		#ifdef ENVMAP_MODE_REFLECTION
			vec3 reflectVec = reflect( cameraToFrag, worldNormal );
		#else
			vec3 reflectVec = refract( cameraToFrag, worldNormal, refractionRatio );
		#endif
	#else
		vec3 reflectVec = vReflect;
	#endif
	#ifdef ENVMAP_TYPE_CUBE
		vec4 envColor = textureCube( envMap, vec3( flipEnvMap * reflectVec.x, reflectVec.yz ) );
	#else
		vec4 envColor = vec4( 0.0 );
	#endif
	#ifdef ENVMAP_BLENDING_MULTIPLY
		outgoingLight = mix( outgoingLight, outgoingLight * envColor.xyz, specularStrength * reflectivity );
	#elif defined( ENVMAP_BLENDING_MIX )
		outgoingLight = mix( outgoingLight, envColor.xyz, specularStrength * reflectivity );
	#elif defined( ENVMAP_BLENDING_ADD )
		outgoingLight += envColor.xyz * specularStrength * reflectivity;
	#endif
#endif`,$P=`#ifdef USE_ENVMAP
	uniform float envMapIntensity;
	uniform float flipEnvMap;
	#ifdef ENVMAP_TYPE_CUBE
		uniform samplerCube envMap;
	#else
		uniform sampler2D envMap;
	#endif
	
#endif`,YP=`#ifdef USE_ENVMAP
	uniform float reflectivity;
	#if defined( USE_BUMPMAP ) || defined( USE_NORMALMAP ) || defined( PHONG ) || defined( LAMBERT )
		#define ENV_WORLDPOS
	#endif
	#ifdef ENV_WORLDPOS
		varying vec3 vWorldPosition;
		uniform float refractionRatio;
	#else
		varying vec3 vReflect;
	#endif
#endif`,qP=`#ifdef USE_ENVMAP
	#if defined( USE_BUMPMAP ) || defined( USE_NORMALMAP ) || defined( PHONG ) || defined( LAMBERT )
		#define ENV_WORLDPOS
	#endif
	#ifdef ENV_WORLDPOS
		
		varying vec3 vWorldPosition;
	#else
		varying vec3 vReflect;
		uniform float refractionRatio;
	#endif
#endif`,KP=`#ifdef USE_ENVMAP
	#ifdef ENV_WORLDPOS
		vWorldPosition = worldPosition.xyz;
	#else
		vec3 cameraToVertex;
		if ( isOrthographic ) {
			cameraToVertex = normalize( vec3( - viewMatrix[ 0 ][ 2 ], - viewMatrix[ 1 ][ 2 ], - viewMatrix[ 2 ][ 2 ] ) );
		} else {
			cameraToVertex = normalize( worldPosition.xyz - cameraPosition );
		}
		vec3 worldNormal = inverseTransformDirection( transformedNormal, viewMatrix );
		#ifdef ENVMAP_MODE_REFLECTION
			vReflect = reflect( cameraToVertex, worldNormal );
		#else
			vReflect = refract( cameraToVertex, worldNormal, refractionRatio );
		#endif
	#endif
#endif`,ZP=`#ifdef USE_FOG
	vFogDepth = - mvPosition.z;
#endif`,QP=`#ifdef USE_FOG
	varying float vFogDepth;
#endif`,JP=`#ifdef USE_FOG
	#ifdef FOG_EXP2
		float fogFactor = 1.0 - exp( - fogDensity * fogDensity * vFogDepth * vFogDepth );
	#else
		float fogFactor = smoothstep( fogNear, fogFar, vFogDepth );
	#endif
	gl_FragColor.rgb = mix( gl_FragColor.rgb, fogColor, fogFactor );
#endif`,eL=`#ifdef USE_FOG
	uniform vec3 fogColor;
	varying float vFogDepth;
	#ifdef FOG_EXP2
		uniform float fogDensity;
	#else
		uniform float fogNear;
		uniform float fogFar;
	#endif
#endif`,tL=`#ifdef USE_GRADIENTMAP
	uniform sampler2D gradientMap;
#endif
vec3 getGradientIrradiance( vec3 normal, vec3 lightDirection ) {
	float dotNL = dot( normal, lightDirection );
	vec2 coord = vec2( dotNL * 0.5 + 0.5, 0.0 );
	#ifdef USE_GRADIENTMAP
		return vec3( texture2D( gradientMap, coord ).r );
	#else
		vec2 fw = fwidth( coord ) * 0.5;
		return mix( vec3( 0.7 ), vec3( 1.0 ), smoothstep( 0.7 - fw.x, 0.7 + fw.x, coord.x ) );
	#endif
}`,nL=`#ifdef USE_LIGHTMAP
	vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );
	vec3 lightMapIrradiance = lightMapTexel.rgb * lightMapIntensity;
	reflectedLight.indirectDiffuse += lightMapIrradiance;
#endif`,iL=`#ifdef USE_LIGHTMAP
	uniform sampler2D lightMap;
	uniform float lightMapIntensity;
#endif`,rL=`LambertMaterial material;
material.diffuseColor = diffuseColor.rgb;
material.specularStrength = specularStrength;`,sL=`varying vec3 vViewPosition;
struct LambertMaterial {
	vec3 diffuseColor;
	float specularStrength;
};
void RE_Direct_Lambert( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in LambertMaterial material, inout ReflectedLight reflectedLight ) {
	float dotNL = saturate( dot( geometryNormal, directLight.direction ) );
	vec3 irradiance = dotNL * directLight.color;
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
void RE_IndirectDiffuse_Lambert( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in LambertMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
#define RE_Direct				RE_Direct_Lambert
#define RE_IndirectDiffuse		RE_IndirectDiffuse_Lambert`,oL=`uniform bool receiveShadow;
uniform vec3 ambientLightColor;
#if defined( USE_LIGHT_PROBES )
	uniform vec3 lightProbe[ 9 ];
#endif
vec3 shGetIrradianceAt( in vec3 normal, in vec3 shCoefficients[ 9 ] ) {
	float x = normal.x, y = normal.y, z = normal.z;
	vec3 result = shCoefficients[ 0 ] * 0.886227;
	result += shCoefficients[ 1 ] * 2.0 * 0.511664 * y;
	result += shCoefficients[ 2 ] * 2.0 * 0.511664 * z;
	result += shCoefficients[ 3 ] * 2.0 * 0.511664 * x;
	result += shCoefficients[ 4 ] * 2.0 * 0.429043 * x * y;
	result += shCoefficients[ 5 ] * 2.0 * 0.429043 * y * z;
	result += shCoefficients[ 6 ] * ( 0.743125 * z * z - 0.247708 );
	result += shCoefficients[ 7 ] * 2.0 * 0.429043 * x * z;
	result += shCoefficients[ 8 ] * 0.429043 * ( x * x - y * y );
	return result;
}
vec3 getLightProbeIrradiance( const in vec3 lightProbe[ 9 ], const in vec3 normal ) {
	vec3 worldNormal = inverseTransformDirection( normal, viewMatrix );
	vec3 irradiance = shGetIrradianceAt( worldNormal, lightProbe );
	return irradiance;
}
vec3 getAmbientLightIrradiance( const in vec3 ambientLightColor ) {
	vec3 irradiance = ambientLightColor;
	return irradiance;
}
float getDistanceAttenuation( const in float lightDistance, const in float cutoffDistance, const in float decayExponent ) {
	#if defined ( LEGACY_LIGHTS )
		if ( cutoffDistance > 0.0 && decayExponent > 0.0 ) {
			return pow( saturate( - lightDistance / cutoffDistance + 1.0 ), decayExponent );
		}
		return 1.0;
	#else
		float distanceFalloff = 1.0 / max( pow( lightDistance, decayExponent ), 0.01 );
		if ( cutoffDistance > 0.0 ) {
			distanceFalloff *= pow2( saturate( 1.0 - pow4( lightDistance / cutoffDistance ) ) );
		}
		return distanceFalloff;
	#endif
}
float getSpotAttenuation( const in float coneCosine, const in float penumbraCosine, const in float angleCosine ) {
	return smoothstep( coneCosine, penumbraCosine, angleCosine );
}
#if NUM_DIR_LIGHTS > 0
	struct DirectionalLight {
		vec3 direction;
		vec3 color;
	};
	uniform DirectionalLight directionalLights[ NUM_DIR_LIGHTS ];
	void getDirectionalLightInfo( const in DirectionalLight directionalLight, out IncidentLight light ) {
		light.color = directionalLight.color;
		light.direction = directionalLight.direction;
		light.visible = true;
	}
#endif
#if NUM_POINT_LIGHTS > 0
	struct PointLight {
		vec3 position;
		vec3 color;
		float distance;
		float decay;
	};
	uniform PointLight pointLights[ NUM_POINT_LIGHTS ];
	void getPointLightInfo( const in PointLight pointLight, const in vec3 geometryPosition, out IncidentLight light ) {
		vec3 lVector = pointLight.position - geometryPosition;
		light.direction = normalize( lVector );
		float lightDistance = length( lVector );
		light.color = pointLight.color;
		light.color *= getDistanceAttenuation( lightDistance, pointLight.distance, pointLight.decay );
		light.visible = ( light.color != vec3( 0.0 ) );
	}
#endif
#if NUM_SPOT_LIGHTS > 0
	struct SpotLight {
		vec3 position;
		vec3 direction;
		vec3 color;
		float distance;
		float decay;
		float coneCos;
		float penumbraCos;
	};
	uniform SpotLight spotLights[ NUM_SPOT_LIGHTS ];
	void getSpotLightInfo( const in SpotLight spotLight, const in vec3 geometryPosition, out IncidentLight light ) {
		vec3 lVector = spotLight.position - geometryPosition;
		light.direction = normalize( lVector );
		float angleCos = dot( light.direction, spotLight.direction );
		float spotAttenuation = getSpotAttenuation( spotLight.coneCos, spotLight.penumbraCos, angleCos );
		if ( spotAttenuation > 0.0 ) {
			float lightDistance = length( lVector );
			light.color = spotLight.color * spotAttenuation;
			light.color *= getDistanceAttenuation( lightDistance, spotLight.distance, spotLight.decay );
			light.visible = ( light.color != vec3( 0.0 ) );
		} else {
			light.color = vec3( 0.0 );
			light.visible = false;
		}
	}
#endif
#if NUM_RECT_AREA_LIGHTS > 0
	struct RectAreaLight {
		vec3 color;
		vec3 position;
		vec3 halfWidth;
		vec3 halfHeight;
	};
	uniform sampler2D ltc_1;	uniform sampler2D ltc_2;
	uniform RectAreaLight rectAreaLights[ NUM_RECT_AREA_LIGHTS ];
#endif
#if NUM_HEMI_LIGHTS > 0
	struct HemisphereLight {
		vec3 direction;
		vec3 skyColor;
		vec3 groundColor;
	};
	uniform HemisphereLight hemisphereLights[ NUM_HEMI_LIGHTS ];
	vec3 getHemisphereLightIrradiance( const in HemisphereLight hemiLight, const in vec3 normal ) {
		float dotNL = dot( normal, hemiLight.direction );
		float hemiDiffuseWeight = 0.5 * dotNL + 0.5;
		vec3 irradiance = mix( hemiLight.groundColor, hemiLight.skyColor, hemiDiffuseWeight );
		return irradiance;
	}
#endif`,aL=`#ifdef USE_ENVMAP
	vec3 getIBLIrradiance( const in vec3 normal ) {
		#ifdef ENVMAP_TYPE_CUBE_UV
			vec3 worldNormal = inverseTransformDirection( normal, viewMatrix );
			vec4 envMapColor = textureCubeUV( envMap, worldNormal, 1.0 );
			return PI * envMapColor.rgb * envMapIntensity;
		#else
			return vec3( 0.0 );
		#endif
	}
	vec3 getIBLRadiance( const in vec3 viewDir, const in vec3 normal, const in float roughness ) {
		#ifdef ENVMAP_TYPE_CUBE_UV
			vec3 reflectVec = reflect( - viewDir, normal );
			reflectVec = normalize( mix( reflectVec, normal, roughness * roughness) );
			reflectVec = inverseTransformDirection( reflectVec, viewMatrix );
			vec4 envMapColor = textureCubeUV( envMap, reflectVec, roughness );
			return envMapColor.rgb * envMapIntensity;
		#else
			return vec3( 0.0 );
		#endif
	}
	#ifdef USE_ANISOTROPY
		vec3 getIBLAnisotropyRadiance( const in vec3 viewDir, const in vec3 normal, const in float roughness, const in vec3 bitangent, const in float anisotropy ) {
			#ifdef ENVMAP_TYPE_CUBE_UV
				vec3 bentNormal = cross( bitangent, viewDir );
				bentNormal = normalize( cross( bentNormal, bitangent ) );
				bentNormal = normalize( mix( bentNormal, normal, pow2( pow2( 1.0 - anisotropy * ( 1.0 - roughness ) ) ) ) );
				return getIBLRadiance( viewDir, bentNormal, roughness );
			#else
				return vec3( 0.0 );
			#endif
		}
	#endif
#endif`,lL=`ToonMaterial material;
material.diffuseColor = diffuseColor.rgb;`,cL=`varying vec3 vViewPosition;
struct ToonMaterial {
	vec3 diffuseColor;
};
void RE_Direct_Toon( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in ToonMaterial material, inout ReflectedLight reflectedLight ) {
	vec3 irradiance = getGradientIrradiance( geometryNormal, directLight.direction ) * directLight.color;
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
void RE_IndirectDiffuse_Toon( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in ToonMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
#define RE_Direct				RE_Direct_Toon
#define RE_IndirectDiffuse		RE_IndirectDiffuse_Toon`,uL=`BlinnPhongMaterial material;
material.diffuseColor = diffuseColor.rgb;
material.specularColor = specular;
material.specularShininess = shininess;
material.specularStrength = specularStrength;`,fL=`varying vec3 vViewPosition;
struct BlinnPhongMaterial {
	vec3 diffuseColor;
	vec3 specularColor;
	float specularShininess;
	float specularStrength;
};
void RE_Direct_BlinnPhong( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in BlinnPhongMaterial material, inout ReflectedLight reflectedLight ) {
	float dotNL = saturate( dot( geometryNormal, directLight.direction ) );
	vec3 irradiance = dotNL * directLight.color;
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
	reflectedLight.directSpecular += irradiance * BRDF_BlinnPhong( directLight.direction, geometryViewDir, geometryNormal, material.specularColor, material.specularShininess ) * material.specularStrength;
}
void RE_IndirectDiffuse_BlinnPhong( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in BlinnPhongMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
#define RE_Direct				RE_Direct_BlinnPhong
#define RE_IndirectDiffuse		RE_IndirectDiffuse_BlinnPhong`,dL=`PhysicalMaterial material;
material.diffuseColor = diffuseColor.rgb * ( 1.0 - metalnessFactor );
vec3 dxy = max( abs( dFdx( nonPerturbedNormal ) ), abs( dFdy( nonPerturbedNormal ) ) );
float geometryRoughness = max( max( dxy.x, dxy.y ), dxy.z );
material.roughness = max( roughnessFactor, 0.0525 );material.roughness += geometryRoughness;
material.roughness = min( material.roughness, 1.0 );
#ifdef IOR
	material.ior = ior;
	#ifdef USE_SPECULAR
		float specularIntensityFactor = specularIntensity;
		vec3 specularColorFactor = specularColor;
		#ifdef USE_SPECULAR_COLORMAP
			specularColorFactor *= texture2D( specularColorMap, vSpecularColorMapUv ).rgb;
		#endif
		#ifdef USE_SPECULAR_INTENSITYMAP
			specularIntensityFactor *= texture2D( specularIntensityMap, vSpecularIntensityMapUv ).a;
		#endif
		material.specularF90 = mix( specularIntensityFactor, 1.0, metalnessFactor );
	#else
		float specularIntensityFactor = 1.0;
		vec3 specularColorFactor = vec3( 1.0 );
		material.specularF90 = 1.0;
	#endif
	material.specularColor = mix( min( pow2( ( material.ior - 1.0 ) / ( material.ior + 1.0 ) ) * specularColorFactor, vec3( 1.0 ) ) * specularIntensityFactor, diffuseColor.rgb, metalnessFactor );
#else
	material.specularColor = mix( vec3( 0.04 ), diffuseColor.rgb, metalnessFactor );
	material.specularF90 = 1.0;
#endif
#ifdef USE_CLEARCOAT
	material.clearcoat = clearcoat;
	material.clearcoatRoughness = clearcoatRoughness;
	material.clearcoatF0 = vec3( 0.04 );
	material.clearcoatF90 = 1.0;
	#ifdef USE_CLEARCOATMAP
		material.clearcoat *= texture2D( clearcoatMap, vClearcoatMapUv ).x;
	#endif
	#ifdef USE_CLEARCOAT_ROUGHNESSMAP
		material.clearcoatRoughness *= texture2D( clearcoatRoughnessMap, vClearcoatRoughnessMapUv ).y;
	#endif
	material.clearcoat = saturate( material.clearcoat );	material.clearcoatRoughness = max( material.clearcoatRoughness, 0.0525 );
	material.clearcoatRoughness += geometryRoughness;
	material.clearcoatRoughness = min( material.clearcoatRoughness, 1.0 );
#endif
#ifdef USE_IRIDESCENCE
	material.iridescence = iridescence;
	material.iridescenceIOR = iridescenceIOR;
	#ifdef USE_IRIDESCENCEMAP
		material.iridescence *= texture2D( iridescenceMap, vIridescenceMapUv ).r;
	#endif
	#ifdef USE_IRIDESCENCE_THICKNESSMAP
		material.iridescenceThickness = (iridescenceThicknessMaximum - iridescenceThicknessMinimum) * texture2D( iridescenceThicknessMap, vIridescenceThicknessMapUv ).g + iridescenceThicknessMinimum;
	#else
		material.iridescenceThickness = iridescenceThicknessMaximum;
	#endif
#endif
#ifdef USE_SHEEN
	material.sheenColor = sheenColor;
	#ifdef USE_SHEEN_COLORMAP
		material.sheenColor *= texture2D( sheenColorMap, vSheenColorMapUv ).rgb;
	#endif
	material.sheenRoughness = clamp( sheenRoughness, 0.07, 1.0 );
	#ifdef USE_SHEEN_ROUGHNESSMAP
		material.sheenRoughness *= texture2D( sheenRoughnessMap, vSheenRoughnessMapUv ).a;
	#endif
#endif
#ifdef USE_ANISOTROPY
	#ifdef USE_ANISOTROPYMAP
		mat2 anisotropyMat = mat2( anisotropyVector.x, anisotropyVector.y, - anisotropyVector.y, anisotropyVector.x );
		vec3 anisotropyPolar = texture2D( anisotropyMap, vAnisotropyMapUv ).rgb;
		vec2 anisotropyV = anisotropyMat * normalize( 2.0 * anisotropyPolar.rg - vec2( 1.0 ) ) * anisotropyPolar.b;
	#else
		vec2 anisotropyV = anisotropyVector;
	#endif
	material.anisotropy = length( anisotropyV );
	if( material.anisotropy == 0.0 ) {
		anisotropyV = vec2( 1.0, 0.0 );
	} else {
		anisotropyV /= material.anisotropy;
		material.anisotropy = saturate( material.anisotropy );
	}
	material.alphaT = mix( pow2( material.roughness ), 1.0, pow2( material.anisotropy ) );
	material.anisotropyT = tbn[ 0 ] * anisotropyV.x + tbn[ 1 ] * anisotropyV.y;
	material.anisotropyB = tbn[ 1 ] * anisotropyV.x - tbn[ 0 ] * anisotropyV.y;
#endif`,hL=`struct PhysicalMaterial {
	vec3 diffuseColor;
	float roughness;
	vec3 specularColor;
	float specularF90;
	#ifdef USE_CLEARCOAT
		float clearcoat;
		float clearcoatRoughness;
		vec3 clearcoatF0;
		float clearcoatF90;
	#endif
	#ifdef USE_IRIDESCENCE
		float iridescence;
		float iridescenceIOR;
		float iridescenceThickness;
		vec3 iridescenceFresnel;
		vec3 iridescenceF0;
	#endif
	#ifdef USE_SHEEN
		vec3 sheenColor;
		float sheenRoughness;
	#endif
	#ifdef IOR
		float ior;
	#endif
	#ifdef USE_TRANSMISSION
		float transmission;
		float transmissionAlpha;
		float thickness;
		float attenuationDistance;
		vec3 attenuationColor;
	#endif
	#ifdef USE_ANISOTROPY
		float anisotropy;
		float alphaT;
		vec3 anisotropyT;
		vec3 anisotropyB;
	#endif
};
vec3 clearcoatSpecularDirect = vec3( 0.0 );
vec3 clearcoatSpecularIndirect = vec3( 0.0 );
vec3 sheenSpecularDirect = vec3( 0.0 );
vec3 sheenSpecularIndirect = vec3(0.0 );
vec3 Schlick_to_F0( const in vec3 f, const in float f90, const in float dotVH ) {
    float x = clamp( 1.0 - dotVH, 0.0, 1.0 );
    float x2 = x * x;
    float x5 = clamp( x * x2 * x2, 0.0, 0.9999 );
    return ( f - vec3( f90 ) * x5 ) / ( 1.0 - x5 );
}
float V_GGX_SmithCorrelated( const in float alpha, const in float dotNL, const in float dotNV ) {
	float a2 = pow2( alpha );
	float gv = dotNL * sqrt( a2 + ( 1.0 - a2 ) * pow2( dotNV ) );
	float gl = dotNV * sqrt( a2 + ( 1.0 - a2 ) * pow2( dotNL ) );
	return 0.5 / max( gv + gl, EPSILON );
}
float D_GGX( const in float alpha, const in float dotNH ) {
	float a2 = pow2( alpha );
	float denom = pow2( dotNH ) * ( a2 - 1.0 ) + 1.0;
	return RECIPROCAL_PI * a2 / pow2( denom );
}
#ifdef USE_ANISOTROPY
	float V_GGX_SmithCorrelated_Anisotropic( const in float alphaT, const in float alphaB, const in float dotTV, const in float dotBV, const in float dotTL, const in float dotBL, const in float dotNV, const in float dotNL ) {
		float gv = dotNL * length( vec3( alphaT * dotTV, alphaB * dotBV, dotNV ) );
		float gl = dotNV * length( vec3( alphaT * dotTL, alphaB * dotBL, dotNL ) );
		float v = 0.5 / ( gv + gl );
		return saturate(v);
	}
	float D_GGX_Anisotropic( const in float alphaT, const in float alphaB, const in float dotNH, const in float dotTH, const in float dotBH ) {
		float a2 = alphaT * alphaB;
		highp vec3 v = vec3( alphaB * dotTH, alphaT * dotBH, a2 * dotNH );
		highp float v2 = dot( v, v );
		float w2 = a2 / v2;
		return RECIPROCAL_PI * a2 * pow2 ( w2 );
	}
#endif
#ifdef USE_CLEARCOAT
	vec3 BRDF_GGX_Clearcoat( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, const in PhysicalMaterial material) {
		vec3 f0 = material.clearcoatF0;
		float f90 = material.clearcoatF90;
		float roughness = material.clearcoatRoughness;
		float alpha = pow2( roughness );
		vec3 halfDir = normalize( lightDir + viewDir );
		float dotNL = saturate( dot( normal, lightDir ) );
		float dotNV = saturate( dot( normal, viewDir ) );
		float dotNH = saturate( dot( normal, halfDir ) );
		float dotVH = saturate( dot( viewDir, halfDir ) );
		vec3 F = F_Schlick( f0, f90, dotVH );
		float V = V_GGX_SmithCorrelated( alpha, dotNL, dotNV );
		float D = D_GGX( alpha, dotNH );
		return F * ( V * D );
	}
#endif
vec3 BRDF_GGX( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, const in PhysicalMaterial material ) {
	vec3 f0 = material.specularColor;
	float f90 = material.specularF90;
	float roughness = material.roughness;
	float alpha = pow2( roughness );
	vec3 halfDir = normalize( lightDir + viewDir );
	float dotNL = saturate( dot( normal, lightDir ) );
	float dotNV = saturate( dot( normal, viewDir ) );
	float dotNH = saturate( dot( normal, halfDir ) );
	float dotVH = saturate( dot( viewDir, halfDir ) );
	vec3 F = F_Schlick( f0, f90, dotVH );
	#ifdef USE_IRIDESCENCE
		F = mix( F, material.iridescenceFresnel, material.iridescence );
	#endif
	#ifdef USE_ANISOTROPY
		float dotTL = dot( material.anisotropyT, lightDir );
		float dotTV = dot( material.anisotropyT, viewDir );
		float dotTH = dot( material.anisotropyT, halfDir );
		float dotBL = dot( material.anisotropyB, lightDir );
		float dotBV = dot( material.anisotropyB, viewDir );
		float dotBH = dot( material.anisotropyB, halfDir );
		float V = V_GGX_SmithCorrelated_Anisotropic( material.alphaT, alpha, dotTV, dotBV, dotTL, dotBL, dotNV, dotNL );
		float D = D_GGX_Anisotropic( material.alphaT, alpha, dotNH, dotTH, dotBH );
	#else
		float V = V_GGX_SmithCorrelated( alpha, dotNL, dotNV );
		float D = D_GGX( alpha, dotNH );
	#endif
	return F * ( V * D );
}
vec2 LTC_Uv( const in vec3 N, const in vec3 V, const in float roughness ) {
	const float LUT_SIZE = 64.0;
	const float LUT_SCALE = ( LUT_SIZE - 1.0 ) / LUT_SIZE;
	const float LUT_BIAS = 0.5 / LUT_SIZE;
	float dotNV = saturate( dot( N, V ) );
	vec2 uv = vec2( roughness, sqrt( 1.0 - dotNV ) );
	uv = uv * LUT_SCALE + LUT_BIAS;
	return uv;
}
float LTC_ClippedSphereFormFactor( const in vec3 f ) {
	float l = length( f );
	return max( ( l * l + f.z ) / ( l + 1.0 ), 0.0 );
}
vec3 LTC_EdgeVectorFormFactor( const in vec3 v1, const in vec3 v2 ) {
	float x = dot( v1, v2 );
	float y = abs( x );
	float a = 0.8543985 + ( 0.4965155 + 0.0145206 * y ) * y;
	float b = 3.4175940 + ( 4.1616724 + y ) * y;
	float v = a / b;
	float theta_sintheta = ( x > 0.0 ) ? v : 0.5 * inversesqrt( max( 1.0 - x * x, 1e-7 ) ) - v;
	return cross( v1, v2 ) * theta_sintheta;
}
vec3 LTC_Evaluate( const in vec3 N, const in vec3 V, const in vec3 P, const in mat3 mInv, const in vec3 rectCoords[ 4 ] ) {
	vec3 v1 = rectCoords[ 1 ] - rectCoords[ 0 ];
	vec3 v2 = rectCoords[ 3 ] - rectCoords[ 0 ];
	vec3 lightNormal = cross( v1, v2 );
	if( dot( lightNormal, P - rectCoords[ 0 ] ) < 0.0 ) return vec3( 0.0 );
	vec3 T1, T2;
	T1 = normalize( V - N * dot( V, N ) );
	T2 = - cross( N, T1 );
	mat3 mat = mInv * transposeMat3( mat3( T1, T2, N ) );
	vec3 coords[ 4 ];
	coords[ 0 ] = mat * ( rectCoords[ 0 ] - P );
	coords[ 1 ] = mat * ( rectCoords[ 1 ] - P );
	coords[ 2 ] = mat * ( rectCoords[ 2 ] - P );
	coords[ 3 ] = mat * ( rectCoords[ 3 ] - P );
	coords[ 0 ] = normalize( coords[ 0 ] );
	coords[ 1 ] = normalize( coords[ 1 ] );
	coords[ 2 ] = normalize( coords[ 2 ] );
	coords[ 3 ] = normalize( coords[ 3 ] );
	vec3 vectorFormFactor = vec3( 0.0 );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 0 ], coords[ 1 ] );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 1 ], coords[ 2 ] );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 2 ], coords[ 3 ] );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 3 ], coords[ 0 ] );
	float result = LTC_ClippedSphereFormFactor( vectorFormFactor );
	return vec3( result );
}
#if defined( USE_SHEEN )
float D_Charlie( float roughness, float dotNH ) {
	float alpha = pow2( roughness );
	float invAlpha = 1.0 / alpha;
	float cos2h = dotNH * dotNH;
	float sin2h = max( 1.0 - cos2h, 0.0078125 );
	return ( 2.0 + invAlpha ) * pow( sin2h, invAlpha * 0.5 ) / ( 2.0 * PI );
}
float V_Neubelt( float dotNV, float dotNL ) {
	return saturate( 1.0 / ( 4.0 * ( dotNL + dotNV - dotNL * dotNV ) ) );
}
vec3 BRDF_Sheen( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, vec3 sheenColor, const in float sheenRoughness ) {
	vec3 halfDir = normalize( lightDir + viewDir );
	float dotNL = saturate( dot( normal, lightDir ) );
	float dotNV = saturate( dot( normal, viewDir ) );
	float dotNH = saturate( dot( normal, halfDir ) );
	float D = D_Charlie( sheenRoughness, dotNH );
	float V = V_Neubelt( dotNV, dotNL );
	return sheenColor * ( D * V );
}
#endif
float IBLSheenBRDF( const in vec3 normal, const in vec3 viewDir, const in float roughness ) {
	float dotNV = saturate( dot( normal, viewDir ) );
	float r2 = roughness * roughness;
	float a = roughness < 0.25 ? -339.2 * r2 + 161.4 * roughness - 25.9 : -8.48 * r2 + 14.3 * roughness - 9.95;
	float b = roughness < 0.25 ? 44.0 * r2 - 23.7 * roughness + 3.26 : 1.97 * r2 - 3.27 * roughness + 0.72;
	float DG = exp( a * dotNV + b ) + ( roughness < 0.25 ? 0.0 : 0.1 * ( roughness - 0.25 ) );
	return saturate( DG * RECIPROCAL_PI );
}
vec2 DFGApprox( const in vec3 normal, const in vec3 viewDir, const in float roughness ) {
	float dotNV = saturate( dot( normal, viewDir ) );
	const vec4 c0 = vec4( - 1, - 0.0275, - 0.572, 0.022 );
	const vec4 c1 = vec4( 1, 0.0425, 1.04, - 0.04 );
	vec4 r = roughness * c0 + c1;
	float a004 = min( r.x * r.x, exp2( - 9.28 * dotNV ) ) * r.x + r.y;
	vec2 fab = vec2( - 1.04, 1.04 ) * a004 + r.zw;
	return fab;
}
vec3 EnvironmentBRDF( const in vec3 normal, const in vec3 viewDir, const in vec3 specularColor, const in float specularF90, const in float roughness ) {
	vec2 fab = DFGApprox( normal, viewDir, roughness );
	return specularColor * fab.x + specularF90 * fab.y;
}
#ifdef USE_IRIDESCENCE
void computeMultiscatteringIridescence( const in vec3 normal, const in vec3 viewDir, const in vec3 specularColor, const in float specularF90, const in float iridescence, const in vec3 iridescenceF0, const in float roughness, inout vec3 singleScatter, inout vec3 multiScatter ) {
#else
void computeMultiscattering( const in vec3 normal, const in vec3 viewDir, const in vec3 specularColor, const in float specularF90, const in float roughness, inout vec3 singleScatter, inout vec3 multiScatter ) {
#endif
	vec2 fab = DFGApprox( normal, viewDir, roughness );
	#ifdef USE_IRIDESCENCE
		vec3 Fr = mix( specularColor, iridescenceF0, iridescence );
	#else
		vec3 Fr = specularColor;
	#endif
	vec3 FssEss = Fr * fab.x + specularF90 * fab.y;
	float Ess = fab.x + fab.y;
	float Ems = 1.0 - Ess;
	vec3 Favg = Fr + ( 1.0 - Fr ) * 0.047619;	vec3 Fms = FssEss * Favg / ( 1.0 - Ems * Favg );
	singleScatter += FssEss;
	multiScatter += Fms * Ems;
}
#if NUM_RECT_AREA_LIGHTS > 0
	void RE_Direct_RectArea_Physical( const in RectAreaLight rectAreaLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
		vec3 normal = geometryNormal;
		vec3 viewDir = geometryViewDir;
		vec3 position = geometryPosition;
		vec3 lightPos = rectAreaLight.position;
		vec3 halfWidth = rectAreaLight.halfWidth;
		vec3 halfHeight = rectAreaLight.halfHeight;
		vec3 lightColor = rectAreaLight.color;
		float roughness = material.roughness;
		vec3 rectCoords[ 4 ];
		rectCoords[ 0 ] = lightPos + halfWidth - halfHeight;		rectCoords[ 1 ] = lightPos - halfWidth - halfHeight;
		rectCoords[ 2 ] = lightPos - halfWidth + halfHeight;
		rectCoords[ 3 ] = lightPos + halfWidth + halfHeight;
		vec2 uv = LTC_Uv( normal, viewDir, roughness );
		vec4 t1 = texture2D( ltc_1, uv );
		vec4 t2 = texture2D( ltc_2, uv );
		mat3 mInv = mat3(
			vec3( t1.x, 0, t1.y ),
			vec3(    0, 1,    0 ),
			vec3( t1.z, 0, t1.w )
		);
		vec3 fresnel = ( material.specularColor * t2.x + ( vec3( 1.0 ) - material.specularColor ) * t2.y );
		reflectedLight.directSpecular += lightColor * fresnel * LTC_Evaluate( normal, viewDir, position, mInv, rectCoords );
		reflectedLight.directDiffuse += lightColor * material.diffuseColor * LTC_Evaluate( normal, viewDir, position, mat3( 1.0 ), rectCoords );
	}
#endif
void RE_Direct_Physical( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
	float dotNL = saturate( dot( geometryNormal, directLight.direction ) );
	vec3 irradiance = dotNL * directLight.color;
	#ifdef USE_CLEARCOAT
		float dotNLcc = saturate( dot( geometryClearcoatNormal, directLight.direction ) );
		vec3 ccIrradiance = dotNLcc * directLight.color;
		clearcoatSpecularDirect += ccIrradiance * BRDF_GGX_Clearcoat( directLight.direction, geometryViewDir, geometryClearcoatNormal, material );
	#endif
	#ifdef USE_SHEEN
		sheenSpecularDirect += irradiance * BRDF_Sheen( directLight.direction, geometryViewDir, geometryNormal, material.sheenColor, material.sheenRoughness );
	#endif
	reflectedLight.directSpecular += irradiance * BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, material );
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
void RE_IndirectDiffuse_Physical( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
void RE_IndirectSpecular_Physical( const in vec3 radiance, const in vec3 irradiance, const in vec3 clearcoatRadiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight) {
	#ifdef USE_CLEARCOAT
		clearcoatSpecularIndirect += clearcoatRadiance * EnvironmentBRDF( geometryClearcoatNormal, geometryViewDir, material.clearcoatF0, material.clearcoatF90, material.clearcoatRoughness );
	#endif
	#ifdef USE_SHEEN
		sheenSpecularIndirect += irradiance * material.sheenColor * IBLSheenBRDF( geometryNormal, geometryViewDir, material.sheenRoughness );
	#endif
	vec3 singleScattering = vec3( 0.0 );
	vec3 multiScattering = vec3( 0.0 );
	vec3 cosineWeightedIrradiance = irradiance * RECIPROCAL_PI;
	#ifdef USE_IRIDESCENCE
		computeMultiscatteringIridescence( geometryNormal, geometryViewDir, material.specularColor, material.specularF90, material.iridescence, material.iridescenceFresnel, material.roughness, singleScattering, multiScattering );
	#else
		computeMultiscattering( geometryNormal, geometryViewDir, material.specularColor, material.specularF90, material.roughness, singleScattering, multiScattering );
	#endif
	vec3 totalScattering = singleScattering + multiScattering;
	vec3 diffuse = material.diffuseColor * ( 1.0 - max( max( totalScattering.r, totalScattering.g ), totalScattering.b ) );
	reflectedLight.indirectSpecular += radiance * singleScattering;
	reflectedLight.indirectSpecular += multiScattering * cosineWeightedIrradiance;
	reflectedLight.indirectDiffuse += diffuse * cosineWeightedIrradiance;
}
#define RE_Direct				RE_Direct_Physical
#define RE_Direct_RectArea		RE_Direct_RectArea_Physical
#define RE_IndirectDiffuse		RE_IndirectDiffuse_Physical
#define RE_IndirectSpecular		RE_IndirectSpecular_Physical
float computeSpecularOcclusion( const in float dotNV, const in float ambientOcclusion, const in float roughness ) {
	return saturate( pow( dotNV + ambientOcclusion, exp2( - 16.0 * roughness - 1.0 ) ) - 1.0 + ambientOcclusion );
}`,pL=`
vec3 geometryPosition = - vViewPosition;
vec3 geometryNormal = normal;
vec3 geometryViewDir = ( isOrthographic ) ? vec3( 0, 0, 1 ) : normalize( vViewPosition );
vec3 geometryClearcoatNormal = vec3( 0.0 );
#ifdef USE_CLEARCOAT
	geometryClearcoatNormal = clearcoatNormal;
#endif
#ifdef USE_IRIDESCENCE
	float dotNVi = saturate( dot( normal, geometryViewDir ) );
	if ( material.iridescenceThickness == 0.0 ) {
		material.iridescence = 0.0;
	} else {
		material.iridescence = saturate( material.iridescence );
	}
	if ( material.iridescence > 0.0 ) {
		material.iridescenceFresnel = evalIridescence( 1.0, material.iridescenceIOR, dotNVi, material.iridescenceThickness, material.specularColor );
		material.iridescenceF0 = Schlick_to_F0( material.iridescenceFresnel, 1.0, dotNVi );
	}
#endif
IncidentLight directLight;
#if ( NUM_POINT_LIGHTS > 0 ) && defined( RE_Direct )
	PointLight pointLight;
	#if defined( USE_SHADOWMAP ) && NUM_POINT_LIGHT_SHADOWS > 0
	PointLightShadow pointLightShadow;
	#endif
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_POINT_LIGHTS; i ++ ) {
		pointLight = pointLights[ i ];
		getPointLightInfo( pointLight, geometryPosition, directLight );
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_POINT_LIGHT_SHADOWS )
		pointLightShadow = pointLightShadows[ i ];
		directLight.color *= ( directLight.visible && receiveShadow ) ? getPointShadow( pointShadowMap[ i ], pointLightShadow.shadowMapSize, pointLightShadow.shadowBias, pointLightShadow.shadowRadius, vPointShadowCoord[ i ], pointLightShadow.shadowCameraNear, pointLightShadow.shadowCameraFar ) : 1.0;
		#endif
		RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if ( NUM_SPOT_LIGHTS > 0 ) && defined( RE_Direct )
	SpotLight spotLight;
	vec4 spotColor;
	vec3 spotLightCoord;
	bool inSpotLightMap;
	#if defined( USE_SHADOWMAP ) && NUM_SPOT_LIGHT_SHADOWS > 0
	SpotLightShadow spotLightShadow;
	#endif
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SPOT_LIGHTS; i ++ ) {
		spotLight = spotLights[ i ];
		getSpotLightInfo( spotLight, geometryPosition, directLight );
		#if ( UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS )
		#define SPOT_LIGHT_MAP_INDEX UNROLLED_LOOP_INDEX
		#elif ( UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS )
		#define SPOT_LIGHT_MAP_INDEX NUM_SPOT_LIGHT_MAPS
		#else
		#define SPOT_LIGHT_MAP_INDEX ( UNROLLED_LOOP_INDEX - NUM_SPOT_LIGHT_SHADOWS + NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS )
		#endif
		#if ( SPOT_LIGHT_MAP_INDEX < NUM_SPOT_LIGHT_MAPS )
			spotLightCoord = vSpotLightCoord[ i ].xyz / vSpotLightCoord[ i ].w;
			inSpotLightMap = all( lessThan( abs( spotLightCoord * 2. - 1. ), vec3( 1.0 ) ) );
			spotColor = texture2D( spotLightMap[ SPOT_LIGHT_MAP_INDEX ], spotLightCoord.xy );
			directLight.color = inSpotLightMap ? directLight.color * spotColor.rgb : directLight.color;
		#endif
		#undef SPOT_LIGHT_MAP_INDEX
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS )
		spotLightShadow = spotLightShadows[ i ];
		directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( spotShadowMap[ i ], spotLightShadow.shadowMapSize, spotLightShadow.shadowBias, spotLightShadow.shadowRadius, vSpotLightCoord[ i ] ) : 1.0;
		#endif
		RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )
	DirectionalLight directionalLight;
	#if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
	DirectionalLightShadow directionalLightShadow;
	#endif
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
		directionalLight = directionalLights[ i ];
		getDirectionalLightInfo( directionalLight, directLight );
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_DIR_LIGHT_SHADOWS )
		directionalLightShadow = directionalLightShadows[ i ];
		directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap[ i ], directionalLightShadow.shadowMapSize, directionalLightShadow.shadowBias, directionalLightShadow.shadowRadius, vDirectionalShadowCoord[ i ] ) : 1.0;
		#endif
		RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if ( NUM_RECT_AREA_LIGHTS > 0 ) && defined( RE_Direct_RectArea )
	RectAreaLight rectAreaLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_RECT_AREA_LIGHTS; i ++ ) {
		rectAreaLight = rectAreaLights[ i ];
		RE_Direct_RectArea( rectAreaLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if defined( RE_IndirectDiffuse )
	vec3 iblIrradiance = vec3( 0.0 );
	vec3 irradiance = getAmbientLightIrradiance( ambientLightColor );
	#if defined( USE_LIGHT_PROBES )
		irradiance += getLightProbeIrradiance( lightProbe, geometryNormal );
	#endif
	#if ( NUM_HEMI_LIGHTS > 0 )
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_HEMI_LIGHTS; i ++ ) {
			irradiance += getHemisphereLightIrradiance( hemisphereLights[ i ], geometryNormal );
		}
		#pragma unroll_loop_end
	#endif
#endif
#if defined( RE_IndirectSpecular )
	vec3 radiance = vec3( 0.0 );
	vec3 clearcoatRadiance = vec3( 0.0 );
#endif`,mL=`#if defined( RE_IndirectDiffuse )
	#ifdef USE_LIGHTMAP
		vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );
		vec3 lightMapIrradiance = lightMapTexel.rgb * lightMapIntensity;
		irradiance += lightMapIrradiance;
	#endif
	#if defined( USE_ENVMAP ) && defined( STANDARD ) && defined( ENVMAP_TYPE_CUBE_UV )
		iblIrradiance += getIBLIrradiance( geometryNormal );
	#endif
#endif
#if defined( USE_ENVMAP ) && defined( RE_IndirectSpecular )
	#ifdef USE_ANISOTROPY
		radiance += getIBLAnisotropyRadiance( geometryViewDir, geometryNormal, material.roughness, material.anisotropyB, material.anisotropy );
	#else
		radiance += getIBLRadiance( geometryViewDir, geometryNormal, material.roughness );
	#endif
	#ifdef USE_CLEARCOAT
		clearcoatRadiance += getIBLRadiance( geometryViewDir, geometryClearcoatNormal, material.clearcoatRoughness );
	#endif
#endif`,gL=`#if defined( RE_IndirectDiffuse )
	RE_IndirectDiffuse( irradiance, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
#endif
#if defined( RE_IndirectSpecular )
	RE_IndirectSpecular( radiance, iblIrradiance, clearcoatRadiance, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
#endif`,vL=`#if defined( USE_LOGDEPTHBUF ) && defined( USE_LOGDEPTHBUF_EXT )
	gl_FragDepthEXT = vIsPerspective == 0.0 ? gl_FragCoord.z : log2( vFragDepth ) * logDepthBufFC * 0.5;
#endif`,_L=`#if defined( USE_LOGDEPTHBUF ) && defined( USE_LOGDEPTHBUF_EXT )
	uniform float logDepthBufFC;
	varying float vFragDepth;
	varying float vIsPerspective;
#endif`,xL=`#ifdef USE_LOGDEPTHBUF
	#ifdef USE_LOGDEPTHBUF_EXT
		varying float vFragDepth;
		varying float vIsPerspective;
	#else
		uniform float logDepthBufFC;
	#endif
#endif`,yL=`#ifdef USE_LOGDEPTHBUF
	#ifdef USE_LOGDEPTHBUF_EXT
		vFragDepth = 1.0 + gl_Position.w;
		vIsPerspective = float( isPerspectiveMatrix( projectionMatrix ) );
	#else
		if ( isPerspectiveMatrix( projectionMatrix ) ) {
			gl_Position.z = log2( max( EPSILON, gl_Position.w + 1.0 ) ) * logDepthBufFC - 1.0;
			gl_Position.z *= gl_Position.w;
		}
	#endif
#endif`,SL=`#ifdef USE_MAP
	vec4 sampledDiffuseColor = texture2D( map, vMapUv );
	#ifdef DECODE_VIDEO_TEXTURE
		sampledDiffuseColor = vec4( mix( pow( sampledDiffuseColor.rgb * 0.9478672986 + vec3( 0.0521327014 ), vec3( 2.4 ) ), sampledDiffuseColor.rgb * 0.0773993808, vec3( lessThanEqual( sampledDiffuseColor.rgb, vec3( 0.04045 ) ) ) ), sampledDiffuseColor.w );
	
	#endif
	diffuseColor *= sampledDiffuseColor;
#endif`,EL=`#ifdef USE_MAP
	uniform sampler2D map;
#endif`,ML=`#if defined( USE_MAP ) || defined( USE_ALPHAMAP )
	#if defined( USE_POINTS_UV )
		vec2 uv = vUv;
	#else
		vec2 uv = ( uvTransform * vec3( gl_PointCoord.x, 1.0 - gl_PointCoord.y, 1 ) ).xy;
	#endif
#endif
#ifdef USE_MAP
	diffuseColor *= texture2D( map, uv );
#endif
#ifdef USE_ALPHAMAP
	diffuseColor.a *= texture2D( alphaMap, uv ).g;
#endif`,wL=`#if defined( USE_POINTS_UV )
	varying vec2 vUv;
#else
	#if defined( USE_MAP ) || defined( USE_ALPHAMAP )
		uniform mat3 uvTransform;
	#endif
#endif
#ifdef USE_MAP
	uniform sampler2D map;
#endif
#ifdef USE_ALPHAMAP
	uniform sampler2D alphaMap;
#endif`,TL=`float metalnessFactor = metalness;
#ifdef USE_METALNESSMAP
	vec4 texelMetalness = texture2D( metalnessMap, vMetalnessMapUv );
	metalnessFactor *= texelMetalness.b;
#endif`,AL=`#ifdef USE_METALNESSMAP
	uniform sampler2D metalnessMap;
#endif`,bL=`#if defined( USE_MORPHCOLORS ) && defined( MORPHTARGETS_TEXTURE )
	vColor *= morphTargetBaseInfluence;
	for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
		#if defined( USE_COLOR_ALPHA )
			if ( morphTargetInfluences[ i ] != 0.0 ) vColor += getMorph( gl_VertexID, i, 2 ) * morphTargetInfluences[ i ];
		#elif defined( USE_COLOR )
			if ( morphTargetInfluences[ i ] != 0.0 ) vColor += getMorph( gl_VertexID, i, 2 ).rgb * morphTargetInfluences[ i ];
		#endif
	}
#endif`,CL=`#ifdef USE_MORPHNORMALS
	objectNormal *= morphTargetBaseInfluence;
	#ifdef MORPHTARGETS_TEXTURE
		for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
			if ( morphTargetInfluences[ i ] != 0.0 ) objectNormal += getMorph( gl_VertexID, i, 1 ).xyz * morphTargetInfluences[ i ];
		}
	#else
		objectNormal += morphNormal0 * morphTargetInfluences[ 0 ];
		objectNormal += morphNormal1 * morphTargetInfluences[ 1 ];
		objectNormal += morphNormal2 * morphTargetInfluences[ 2 ];
		objectNormal += morphNormal3 * morphTargetInfluences[ 3 ];
	#endif
#endif`,RL=`#ifdef USE_MORPHTARGETS
	uniform float morphTargetBaseInfluence;
	#ifdef MORPHTARGETS_TEXTURE
		uniform float morphTargetInfluences[ MORPHTARGETS_COUNT ];
		uniform sampler2DArray morphTargetsTexture;
		uniform ivec2 morphTargetsTextureSize;
		vec4 getMorph( const in int vertexIndex, const in int morphTargetIndex, const in int offset ) {
			int texelIndex = vertexIndex * MORPHTARGETS_TEXTURE_STRIDE + offset;
			int y = texelIndex / morphTargetsTextureSize.x;
			int x = texelIndex - y * morphTargetsTextureSize.x;
			ivec3 morphUV = ivec3( x, y, morphTargetIndex );
			return texelFetch( morphTargetsTexture, morphUV, 0 );
		}
	#else
		#ifndef USE_MORPHNORMALS
			uniform float morphTargetInfluences[ 8 ];
		#else
			uniform float morphTargetInfluences[ 4 ];
		#endif
	#endif
#endif`,PL=`#ifdef USE_MORPHTARGETS
	transformed *= morphTargetBaseInfluence;
	#ifdef MORPHTARGETS_TEXTURE
		for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
			if ( morphTargetInfluences[ i ] != 0.0 ) transformed += getMorph( gl_VertexID, i, 0 ).xyz * morphTargetInfluences[ i ];
		}
	#else
		transformed += morphTarget0 * morphTargetInfluences[ 0 ];
		transformed += morphTarget1 * morphTargetInfluences[ 1 ];
		transformed += morphTarget2 * morphTargetInfluences[ 2 ];
		transformed += morphTarget3 * morphTargetInfluences[ 3 ];
		#ifndef USE_MORPHNORMALS
			transformed += morphTarget4 * morphTargetInfluences[ 4 ];
			transformed += morphTarget5 * morphTargetInfluences[ 5 ];
			transformed += morphTarget6 * morphTargetInfluences[ 6 ];
			transformed += morphTarget7 * morphTargetInfluences[ 7 ];
		#endif
	#endif
#endif`,LL=`float faceDirection = gl_FrontFacing ? 1.0 : - 1.0;
#ifdef FLAT_SHADED
	vec3 fdx = dFdx( vViewPosition );
	vec3 fdy = dFdy( vViewPosition );
	vec3 normal = normalize( cross( fdx, fdy ) );
#else
	vec3 normal = normalize( vNormal );
	#ifdef DOUBLE_SIDED
		normal *= faceDirection;
	#endif
#endif
#if defined( USE_NORMALMAP_TANGENTSPACE ) || defined( USE_CLEARCOAT_NORMALMAP ) || defined( USE_ANISOTROPY )
	#ifdef USE_TANGENT
		mat3 tbn = mat3( normalize( vTangent ), normalize( vBitangent ), normal );
	#else
		mat3 tbn = getTangentFrame( - vViewPosition, normal,
		#if defined( USE_NORMALMAP )
			vNormalMapUv
		#elif defined( USE_CLEARCOAT_NORMALMAP )
			vClearcoatNormalMapUv
		#else
			vUv
		#endif
		);
	#endif
	#if defined( DOUBLE_SIDED ) && ! defined( FLAT_SHADED )
		tbn[0] *= faceDirection;
		tbn[1] *= faceDirection;
	#endif
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	#ifdef USE_TANGENT
		mat3 tbn2 = mat3( normalize( vTangent ), normalize( vBitangent ), normal );
	#else
		mat3 tbn2 = getTangentFrame( - vViewPosition, normal, vClearcoatNormalMapUv );
	#endif
	#if defined( DOUBLE_SIDED ) && ! defined( FLAT_SHADED )
		tbn2[0] *= faceDirection;
		tbn2[1] *= faceDirection;
	#endif
#endif
vec3 nonPerturbedNormal = normal;`,NL=`#ifdef USE_NORMALMAP_OBJECTSPACE
	normal = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
	#ifdef FLIP_SIDED
		normal = - normal;
	#endif
	#ifdef DOUBLE_SIDED
		normal = normal * faceDirection;
	#endif
	normal = normalize( normalMatrix * normal );
#elif defined( USE_NORMALMAP_TANGENTSPACE )
	vec3 mapN = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
	mapN.xy *= normalScale;
	normal = normalize( tbn * mapN );
#elif defined( USE_BUMPMAP )
	normal = perturbNormalArb( - vViewPosition, normal, dHdxy_fwd(), faceDirection );
#endif`,DL=`#ifndef FLAT_SHADED
	varying vec3 vNormal;
	#ifdef USE_TANGENT
		varying vec3 vTangent;
		varying vec3 vBitangent;
	#endif
#endif`,IL=`#ifndef FLAT_SHADED
	varying vec3 vNormal;
	#ifdef USE_TANGENT
		varying vec3 vTangent;
		varying vec3 vBitangent;
	#endif
#endif`,UL=`#ifndef FLAT_SHADED
	vNormal = normalize( transformedNormal );
	#ifdef USE_TANGENT
		vTangent = normalize( transformedTangent );
		vBitangent = normalize( cross( vNormal, vTangent ) * tangent.w );
	#endif
#endif`,OL=`#ifdef USE_NORMALMAP
	uniform sampler2D normalMap;
	uniform vec2 normalScale;
#endif
#ifdef USE_NORMALMAP_OBJECTSPACE
	uniform mat3 normalMatrix;
#endif
#if ! defined ( USE_TANGENT ) && ( defined ( USE_NORMALMAP_TANGENTSPACE ) || defined ( USE_CLEARCOAT_NORMALMAP ) || defined( USE_ANISOTROPY ) )
	mat3 getTangentFrame( vec3 eye_pos, vec3 surf_norm, vec2 uv ) {
		vec3 q0 = dFdx( eye_pos.xyz );
		vec3 q1 = dFdy( eye_pos.xyz );
		vec2 st0 = dFdx( uv.st );
		vec2 st1 = dFdy( uv.st );
		vec3 N = surf_norm;
		vec3 q1perp = cross( q1, N );
		vec3 q0perp = cross( N, q0 );
		vec3 T = q1perp * st0.x + q0perp * st1.x;
		vec3 B = q1perp * st0.y + q0perp * st1.y;
		float det = max( dot( T, T ), dot( B, B ) );
		float scale = ( det == 0.0 ) ? 0.0 : inversesqrt( det );
		return mat3( T * scale, B * scale, N );
	}
#endif`,FL=`#ifdef USE_CLEARCOAT
	vec3 clearcoatNormal = nonPerturbedNormal;
#endif`,kL=`#ifdef USE_CLEARCOAT_NORMALMAP
	vec3 clearcoatMapN = texture2D( clearcoatNormalMap, vClearcoatNormalMapUv ).xyz * 2.0 - 1.0;
	clearcoatMapN.xy *= clearcoatNormalScale;
	clearcoatNormal = normalize( tbn2 * clearcoatMapN );
#endif`,zL=`#ifdef USE_CLEARCOATMAP
	uniform sampler2D clearcoatMap;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	uniform sampler2D clearcoatNormalMap;
	uniform vec2 clearcoatNormalScale;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	uniform sampler2D clearcoatRoughnessMap;
#endif`,BL=`#ifdef USE_IRIDESCENCEMAP
	uniform sampler2D iridescenceMap;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	uniform sampler2D iridescenceThicknessMap;
#endif`,HL=`#ifdef OPAQUE
diffuseColor.a = 1.0;
#endif
#ifdef USE_TRANSMISSION
diffuseColor.a *= material.transmissionAlpha;
#endif
gl_FragColor = vec4( outgoingLight, diffuseColor.a );`,GL=`vec3 packNormalToRGB( const in vec3 normal ) {
	return normalize( normal ) * 0.5 + 0.5;
}
vec3 unpackRGBToNormal( const in vec3 rgb ) {
	return 2.0 * rgb.xyz - 1.0;
}
const float PackUpscale = 256. / 255.;const float UnpackDownscale = 255. / 256.;
const vec3 PackFactors = vec3( 256. * 256. * 256., 256. * 256., 256. );
const vec4 UnpackFactors = UnpackDownscale / vec4( PackFactors, 1. );
const float ShiftRight8 = 1. / 256.;
vec4 packDepthToRGBA( const in float v ) {
	vec4 r = vec4( fract( v * PackFactors ), v );
	r.yzw -= r.xyz * ShiftRight8;	return r * PackUpscale;
}
float unpackRGBAToDepth( const in vec4 v ) {
	return dot( v, UnpackFactors );
}
vec2 packDepthToRG( in highp float v ) {
	return packDepthToRGBA( v ).yx;
}
float unpackRGToDepth( const in highp vec2 v ) {
	return unpackRGBAToDepth( vec4( v.xy, 0.0, 0.0 ) );
}
vec4 pack2HalfToRGBA( vec2 v ) {
	vec4 r = vec4( v.x, fract( v.x * 255.0 ), v.y, fract( v.y * 255.0 ) );
	return vec4( r.x - r.y / 255.0, r.y, r.z - r.w / 255.0, r.w );
}
vec2 unpackRGBATo2Half( vec4 v ) {
	return vec2( v.x + ( v.y / 255.0 ), v.z + ( v.w / 255.0 ) );
}
float viewZToOrthographicDepth( const in float viewZ, const in float near, const in float far ) {
	return ( viewZ + near ) / ( near - far );
}
float orthographicDepthToViewZ( const in float depth, const in float near, const in float far ) {
	return depth * ( near - far ) - near;
}
float viewZToPerspectiveDepth( const in float viewZ, const in float near, const in float far ) {
	return ( ( near + viewZ ) * far ) / ( ( far - near ) * viewZ );
}
float perspectiveDepthToViewZ( const in float depth, const in float near, const in float far ) {
	return ( near * far ) / ( ( far - near ) * depth - far );
}`,VL=`#ifdef PREMULTIPLIED_ALPHA
	gl_FragColor.rgb *= gl_FragColor.a;
#endif`,WL=`vec4 mvPosition = vec4( transformed, 1.0 );
#ifdef USE_BATCHING
	mvPosition = batchingMatrix * mvPosition;
#endif
#ifdef USE_INSTANCING
	mvPosition = instanceMatrix * mvPosition;
#endif
mvPosition = modelViewMatrix * mvPosition;
gl_Position = projectionMatrix * mvPosition;`,jL=`#ifdef DITHERING
	gl_FragColor.rgb = dithering( gl_FragColor.rgb );
#endif`,XL=`#ifdef DITHERING
	vec3 dithering( vec3 color ) {
		float grid_position = rand( gl_FragCoord.xy );
		vec3 dither_shift_RGB = vec3( 0.25 / 255.0, -0.25 / 255.0, 0.25 / 255.0 );
		dither_shift_RGB = mix( 2.0 * dither_shift_RGB, -2.0 * dither_shift_RGB, grid_position );
		return color + dither_shift_RGB;
	}
#endif`,$L=`float roughnessFactor = roughness;
#ifdef USE_ROUGHNESSMAP
	vec4 texelRoughness = texture2D( roughnessMap, vRoughnessMapUv );
	roughnessFactor *= texelRoughness.g;
#endif`,YL=`#ifdef USE_ROUGHNESSMAP
	uniform sampler2D roughnessMap;
#endif`,qL=`#if NUM_SPOT_LIGHT_COORDS > 0
	varying vec4 vSpotLightCoord[ NUM_SPOT_LIGHT_COORDS ];
#endif
#if NUM_SPOT_LIGHT_MAPS > 0
	uniform sampler2D spotLightMap[ NUM_SPOT_LIGHT_MAPS ];
#endif
#ifdef USE_SHADOWMAP
	#if NUM_DIR_LIGHT_SHADOWS > 0
		uniform sampler2D directionalShadowMap[ NUM_DIR_LIGHT_SHADOWS ];
		varying vec4 vDirectionalShadowCoord[ NUM_DIR_LIGHT_SHADOWS ];
		struct DirectionalLightShadow {
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform DirectionalLightShadow directionalLightShadows[ NUM_DIR_LIGHT_SHADOWS ];
	#endif
	#if NUM_SPOT_LIGHT_SHADOWS > 0
		uniform sampler2D spotShadowMap[ NUM_SPOT_LIGHT_SHADOWS ];
		struct SpotLightShadow {
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform SpotLightShadow spotLightShadows[ NUM_SPOT_LIGHT_SHADOWS ];
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
		uniform sampler2D pointShadowMap[ NUM_POINT_LIGHT_SHADOWS ];
		varying vec4 vPointShadowCoord[ NUM_POINT_LIGHT_SHADOWS ];
		struct PointLightShadow {
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
			float shadowCameraNear;
			float shadowCameraFar;
		};
		uniform PointLightShadow pointLightShadows[ NUM_POINT_LIGHT_SHADOWS ];
	#endif
	float texture2DCompare( sampler2D depths, vec2 uv, float compare ) {
		return step( compare, unpackRGBAToDepth( texture2D( depths, uv ) ) );
	}
	vec2 texture2DDistribution( sampler2D shadow, vec2 uv ) {
		return unpackRGBATo2Half( texture2D( shadow, uv ) );
	}
	float VSMShadow (sampler2D shadow, vec2 uv, float compare ){
		float occlusion = 1.0;
		vec2 distribution = texture2DDistribution( shadow, uv );
		float hard_shadow = step( compare , distribution.x );
		if (hard_shadow != 1.0 ) {
			float distance = compare - distribution.x ;
			float variance = max( 0.00000, distribution.y * distribution.y );
			float softness_probability = variance / (variance + distance * distance );			softness_probability = clamp( ( softness_probability - 0.3 ) / ( 0.95 - 0.3 ), 0.0, 1.0 );			occlusion = clamp( max( hard_shadow, softness_probability ), 0.0, 1.0 );
		}
		return occlusion;
	}
	float getShadow( sampler2D shadowMap, vec2 shadowMapSize, float shadowBias, float shadowRadius, vec4 shadowCoord ) {
		float shadow = 1.0;
		shadowCoord.xyz /= shadowCoord.w;
		shadowCoord.z += shadowBias;
		bool inFrustum = shadowCoord.x >= 0.0 && shadowCoord.x <= 1.0 && shadowCoord.y >= 0.0 && shadowCoord.y <= 1.0;
		bool frustumTest = inFrustum && shadowCoord.z <= 1.0;
		if ( frustumTest ) {
		#if defined( SHADOWMAP_TYPE_PCF )
			vec2 texelSize = vec2( 1.0 ) / shadowMapSize;
			float dx0 = - texelSize.x * shadowRadius;
			float dy0 = - texelSize.y * shadowRadius;
			float dx1 = + texelSize.x * shadowRadius;
			float dy1 = + texelSize.y * shadowRadius;
			float dx2 = dx0 / 2.0;
			float dy2 = dy0 / 2.0;
			float dx3 = dx1 / 2.0;
			float dy3 = dy1 / 2.0;
			shadow = (
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx0, dy0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( 0.0, dy0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx1, dy0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx2, dy2 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( 0.0, dy2 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx3, dy2 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx0, 0.0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx2, 0.0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy, shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx3, 0.0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx1, 0.0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx2, dy3 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( 0.0, dy3 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx3, dy3 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx0, dy1 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( 0.0, dy1 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx1, dy1 ), shadowCoord.z )
			) * ( 1.0 / 17.0 );
		#elif defined( SHADOWMAP_TYPE_PCF_SOFT )
			vec2 texelSize = vec2( 1.0 ) / shadowMapSize;
			float dx = texelSize.x;
			float dy = texelSize.y;
			vec2 uv = shadowCoord.xy;
			vec2 f = fract( uv * shadowMapSize + 0.5 );
			uv -= f * texelSize;
			shadow = (
				texture2DCompare( shadowMap, uv, shadowCoord.z ) +
				texture2DCompare( shadowMap, uv + vec2( dx, 0.0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, uv + vec2( 0.0, dy ), shadowCoord.z ) +
				texture2DCompare( shadowMap, uv + texelSize, shadowCoord.z ) +
				mix( texture2DCompare( shadowMap, uv + vec2( -dx, 0.0 ), shadowCoord.z ),
					 texture2DCompare( shadowMap, uv + vec2( 2.0 * dx, 0.0 ), shadowCoord.z ),
					 f.x ) +
				mix( texture2DCompare( shadowMap, uv + vec2( -dx, dy ), shadowCoord.z ),
					 texture2DCompare( shadowMap, uv + vec2( 2.0 * dx, dy ), shadowCoord.z ),
					 f.x ) +
				mix( texture2DCompare( shadowMap, uv + vec2( 0.0, -dy ), shadowCoord.z ),
					 texture2DCompare( shadowMap, uv + vec2( 0.0, 2.0 * dy ), shadowCoord.z ),
					 f.y ) +
				mix( texture2DCompare( shadowMap, uv + vec2( dx, -dy ), shadowCoord.z ),
					 texture2DCompare( shadowMap, uv + vec2( dx, 2.0 * dy ), shadowCoord.z ),
					 f.y ) +
				mix( mix( texture2DCompare( shadowMap, uv + vec2( -dx, -dy ), shadowCoord.z ),
						  texture2DCompare( shadowMap, uv + vec2( 2.0 * dx, -dy ), shadowCoord.z ),
						  f.x ),
					 mix( texture2DCompare( shadowMap, uv + vec2( -dx, 2.0 * dy ), shadowCoord.z ),
						  texture2DCompare( shadowMap, uv + vec2( 2.0 * dx, 2.0 * dy ), shadowCoord.z ),
						  f.x ),
					 f.y )
			) * ( 1.0 / 9.0 );
		#elif defined( SHADOWMAP_TYPE_VSM )
			shadow = VSMShadow( shadowMap, shadowCoord.xy, shadowCoord.z );
		#else
			shadow = texture2DCompare( shadowMap, shadowCoord.xy, shadowCoord.z );
		#endif
		}
		return shadow;
	}
	vec2 cubeToUV( vec3 v, float texelSizeY ) {
		vec3 absV = abs( v );
		float scaleToCube = 1.0 / max( absV.x, max( absV.y, absV.z ) );
		absV *= scaleToCube;
		v *= scaleToCube * ( 1.0 - 2.0 * texelSizeY );
		vec2 planar = v.xy;
		float almostATexel = 1.5 * texelSizeY;
		float almostOne = 1.0 - almostATexel;
		if ( absV.z >= almostOne ) {
			if ( v.z > 0.0 )
				planar.x = 4.0 - v.x;
		} else if ( absV.x >= almostOne ) {
			float signX = sign( v.x );
			planar.x = v.z * signX + 2.0 * signX;
		} else if ( absV.y >= almostOne ) {
			float signY = sign( v.y );
			planar.x = v.x + 2.0 * signY + 2.0;
			planar.y = v.z * signY - 2.0;
		}
		return vec2( 0.125, 0.25 ) * planar + vec2( 0.375, 0.75 );
	}
	float getPointShadow( sampler2D shadowMap, vec2 shadowMapSize, float shadowBias, float shadowRadius, vec4 shadowCoord, float shadowCameraNear, float shadowCameraFar ) {
		vec2 texelSize = vec2( 1.0 ) / ( shadowMapSize * vec2( 4.0, 2.0 ) );
		vec3 lightToPosition = shadowCoord.xyz;
		float dp = ( length( lightToPosition ) - shadowCameraNear ) / ( shadowCameraFar - shadowCameraNear );		dp += shadowBias;
		vec3 bd3D = normalize( lightToPosition );
		#if defined( SHADOWMAP_TYPE_PCF ) || defined( SHADOWMAP_TYPE_PCF_SOFT ) || defined( SHADOWMAP_TYPE_VSM )
			vec2 offset = vec2( - 1, 1 ) * shadowRadius * texelSize.y;
			return (
				texture2DCompare( shadowMap, cubeToUV( bd3D + offset.xyy, texelSize.y ), dp ) +
				texture2DCompare( shadowMap, cubeToUV( bd3D + offset.yyy, texelSize.y ), dp ) +
				texture2DCompare( shadowMap, cubeToUV( bd3D + offset.xyx, texelSize.y ), dp ) +
				texture2DCompare( shadowMap, cubeToUV( bd3D + offset.yyx, texelSize.y ), dp ) +
				texture2DCompare( shadowMap, cubeToUV( bd3D, texelSize.y ), dp ) +
				texture2DCompare( shadowMap, cubeToUV( bd3D + offset.xxy, texelSize.y ), dp ) +
				texture2DCompare( shadowMap, cubeToUV( bd3D + offset.yxy, texelSize.y ), dp ) +
				texture2DCompare( shadowMap, cubeToUV( bd3D + offset.xxx, texelSize.y ), dp ) +
				texture2DCompare( shadowMap, cubeToUV( bd3D + offset.yxx, texelSize.y ), dp )
			) * ( 1.0 / 9.0 );
		#else
			return texture2DCompare( shadowMap, cubeToUV( bd3D, texelSize.y ), dp );
		#endif
	}
#endif`,KL=`#if NUM_SPOT_LIGHT_COORDS > 0
	uniform mat4 spotLightMatrix[ NUM_SPOT_LIGHT_COORDS ];
	varying vec4 vSpotLightCoord[ NUM_SPOT_LIGHT_COORDS ];
#endif
#ifdef USE_SHADOWMAP
	#if NUM_DIR_LIGHT_SHADOWS > 0
		uniform mat4 directionalShadowMatrix[ NUM_DIR_LIGHT_SHADOWS ];
		varying vec4 vDirectionalShadowCoord[ NUM_DIR_LIGHT_SHADOWS ];
		struct DirectionalLightShadow {
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform DirectionalLightShadow directionalLightShadows[ NUM_DIR_LIGHT_SHADOWS ];
	#endif
	#if NUM_SPOT_LIGHT_SHADOWS > 0
		struct SpotLightShadow {
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform SpotLightShadow spotLightShadows[ NUM_SPOT_LIGHT_SHADOWS ];
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
		uniform mat4 pointShadowMatrix[ NUM_POINT_LIGHT_SHADOWS ];
		varying vec4 vPointShadowCoord[ NUM_POINT_LIGHT_SHADOWS ];
		struct PointLightShadow {
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
			float shadowCameraNear;
			float shadowCameraFar;
		};
		uniform PointLightShadow pointLightShadows[ NUM_POINT_LIGHT_SHADOWS ];
	#endif
#endif`,ZL=`#if ( defined( USE_SHADOWMAP ) && ( NUM_DIR_LIGHT_SHADOWS > 0 || NUM_POINT_LIGHT_SHADOWS > 0 ) ) || ( NUM_SPOT_LIGHT_COORDS > 0 )
	vec3 shadowWorldNormal = inverseTransformDirection( transformedNormal, viewMatrix );
	vec4 shadowWorldPosition;
#endif
#if defined( USE_SHADOWMAP )
	#if NUM_DIR_LIGHT_SHADOWS > 0
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_DIR_LIGHT_SHADOWS; i ++ ) {
			shadowWorldPosition = worldPosition + vec4( shadowWorldNormal * directionalLightShadows[ i ].shadowNormalBias, 0 );
			vDirectionalShadowCoord[ i ] = directionalShadowMatrix[ i ] * shadowWorldPosition;
		}
		#pragma unroll_loop_end
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_POINT_LIGHT_SHADOWS; i ++ ) {
			shadowWorldPosition = worldPosition + vec4( shadowWorldNormal * pointLightShadows[ i ].shadowNormalBias, 0 );
			vPointShadowCoord[ i ] = pointShadowMatrix[ i ] * shadowWorldPosition;
		}
		#pragma unroll_loop_end
	#endif
#endif
#if NUM_SPOT_LIGHT_COORDS > 0
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SPOT_LIGHT_COORDS; i ++ ) {
		shadowWorldPosition = worldPosition;
		#if ( defined( USE_SHADOWMAP ) && UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS )
			shadowWorldPosition.xyz += shadowWorldNormal * spotLightShadows[ i ].shadowNormalBias;
		#endif
		vSpotLightCoord[ i ] = spotLightMatrix[ i ] * shadowWorldPosition;
	}
	#pragma unroll_loop_end
#endif`,QL=`float getShadowMask() {
	float shadow = 1.0;
	#ifdef USE_SHADOWMAP
	#if NUM_DIR_LIGHT_SHADOWS > 0
	DirectionalLightShadow directionalLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_DIR_LIGHT_SHADOWS; i ++ ) {
		directionalLight = directionalLightShadows[ i ];
		shadow *= receiveShadow ? getShadow( directionalShadowMap[ i ], directionalLight.shadowMapSize, directionalLight.shadowBias, directionalLight.shadowRadius, vDirectionalShadowCoord[ i ] ) : 1.0;
	}
	#pragma unroll_loop_end
	#endif
	#if NUM_SPOT_LIGHT_SHADOWS > 0
	SpotLightShadow spotLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SPOT_LIGHT_SHADOWS; i ++ ) {
		spotLight = spotLightShadows[ i ];
		shadow *= receiveShadow ? getShadow( spotShadowMap[ i ], spotLight.shadowMapSize, spotLight.shadowBias, spotLight.shadowRadius, vSpotLightCoord[ i ] ) : 1.0;
	}
	#pragma unroll_loop_end
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
	PointLightShadow pointLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_POINT_LIGHT_SHADOWS; i ++ ) {
		pointLight = pointLightShadows[ i ];
		shadow *= receiveShadow ? getPointShadow( pointShadowMap[ i ], pointLight.shadowMapSize, pointLight.shadowBias, pointLight.shadowRadius, vPointShadowCoord[ i ], pointLight.shadowCameraNear, pointLight.shadowCameraFar ) : 1.0;
	}
	#pragma unroll_loop_end
	#endif
	#endif
	return shadow;
}`,JL=`#ifdef USE_SKINNING
	mat4 boneMatX = getBoneMatrix( skinIndex.x );
	mat4 boneMatY = getBoneMatrix( skinIndex.y );
	mat4 boneMatZ = getBoneMatrix( skinIndex.z );
	mat4 boneMatW = getBoneMatrix( skinIndex.w );
#endif`,e2=`#ifdef USE_SKINNING
	uniform mat4 bindMatrix;
	uniform mat4 bindMatrixInverse;
	uniform highp sampler2D boneTexture;
	mat4 getBoneMatrix( const in float i ) {
		int size = textureSize( boneTexture, 0 ).x;
		int j = int( i ) * 4;
		int x = j % size;
		int y = j / size;
		vec4 v1 = texelFetch( boneTexture, ivec2( x, y ), 0 );
		vec4 v2 = texelFetch( boneTexture, ivec2( x + 1, y ), 0 );
		vec4 v3 = texelFetch( boneTexture, ivec2( x + 2, y ), 0 );
		vec4 v4 = texelFetch( boneTexture, ivec2( x + 3, y ), 0 );
		return mat4( v1, v2, v3, v4 );
	}
#endif`,t2=`#ifdef USE_SKINNING
	vec4 skinVertex = bindMatrix * vec4( transformed, 1.0 );
	vec4 skinned = vec4( 0.0 );
	skinned += boneMatX * skinVertex * skinWeight.x;
	skinned += boneMatY * skinVertex * skinWeight.y;
	skinned += boneMatZ * skinVertex * skinWeight.z;
	skinned += boneMatW * skinVertex * skinWeight.w;
	transformed = ( bindMatrixInverse * skinned ).xyz;
#endif`,n2=`#ifdef USE_SKINNING
	mat4 skinMatrix = mat4( 0.0 );
	skinMatrix += skinWeight.x * boneMatX;
	skinMatrix += skinWeight.y * boneMatY;
	skinMatrix += skinWeight.z * boneMatZ;
	skinMatrix += skinWeight.w * boneMatW;
	skinMatrix = bindMatrixInverse * skinMatrix * bindMatrix;
	objectNormal = vec4( skinMatrix * vec4( objectNormal, 0.0 ) ).xyz;
	#ifdef USE_TANGENT
		objectTangent = vec4( skinMatrix * vec4( objectTangent, 0.0 ) ).xyz;
	#endif
#endif`,i2=`float specularStrength;
#ifdef USE_SPECULARMAP
	vec4 texelSpecular = texture2D( specularMap, vSpecularMapUv );
	specularStrength = texelSpecular.r;
#else
	specularStrength = 1.0;
#endif`,r2=`#ifdef USE_SPECULARMAP
	uniform sampler2D specularMap;
#endif`,s2=`#if defined( TONE_MAPPING )
	gl_FragColor.rgb = toneMapping( gl_FragColor.rgb );
#endif`,o2=`#ifndef saturate
#define saturate( a ) clamp( a, 0.0, 1.0 )
#endif
uniform float toneMappingExposure;
vec3 LinearToneMapping( vec3 color ) {
	return saturate( toneMappingExposure * color );
}
vec3 ReinhardToneMapping( vec3 color ) {
	color *= toneMappingExposure;
	return saturate( color / ( vec3( 1.0 ) + color ) );
}
vec3 OptimizedCineonToneMapping( vec3 color ) {
	color *= toneMappingExposure;
	color = max( vec3( 0.0 ), color - 0.004 );
	return pow( ( color * ( 6.2 * color + 0.5 ) ) / ( color * ( 6.2 * color + 1.7 ) + 0.06 ), vec3( 2.2 ) );
}
vec3 RRTAndODTFit( vec3 v ) {
	vec3 a = v * ( v + 0.0245786 ) - 0.000090537;
	vec3 b = v * ( 0.983729 * v + 0.4329510 ) + 0.238081;
	return a / b;
}
vec3 ACESFilmicToneMapping( vec3 color ) {
	const mat3 ACESInputMat = mat3(
		vec3( 0.59719, 0.07600, 0.02840 ),		vec3( 0.35458, 0.90834, 0.13383 ),
		vec3( 0.04823, 0.01566, 0.83777 )
	);
	const mat3 ACESOutputMat = mat3(
		vec3(  1.60475, -0.10208, -0.00327 ),		vec3( -0.53108,  1.10813, -0.07276 ),
		vec3( -0.07367, -0.00605,  1.07602 )
	);
	color *= toneMappingExposure / 0.6;
	color = ACESInputMat * color;
	color = RRTAndODTFit( color );
	color = ACESOutputMat * color;
	return saturate( color );
}
const mat3 LINEAR_REC2020_TO_LINEAR_SRGB = mat3(
	vec3( 1.6605, - 0.1246, - 0.0182 ),
	vec3( - 0.5876, 1.1329, - 0.1006 ),
	vec3( - 0.0728, - 0.0083, 1.1187 )
);
const mat3 LINEAR_SRGB_TO_LINEAR_REC2020 = mat3(
	vec3( 0.6274, 0.0691, 0.0164 ),
	vec3( 0.3293, 0.9195, 0.0880 ),
	vec3( 0.0433, 0.0113, 0.8956 )
);
vec3 agxDefaultContrastApprox( vec3 x ) {
	vec3 x2 = x * x;
	vec3 x4 = x2 * x2;
	return + 15.5 * x4 * x2
		- 40.14 * x4 * x
		+ 31.96 * x4
		- 6.868 * x2 * x
		+ 0.4298 * x2
		+ 0.1191 * x
		- 0.00232;
}
vec3 AgXToneMapping( vec3 color ) {
	const mat3 AgXInsetMatrix = mat3(
		vec3( 0.856627153315983, 0.137318972929847, 0.11189821299995 ),
		vec3( 0.0951212405381588, 0.761241990602591, 0.0767994186031903 ),
		vec3( 0.0482516061458583, 0.101439036467562, 0.811302368396859 )
	);
	const mat3 AgXOutsetMatrix = mat3(
		vec3( 1.1271005818144368, - 0.1413297634984383, - 0.14132976349843826 ),
		vec3( - 0.11060664309660323, 1.157823702216272, - 0.11060664309660294 ),
		vec3( - 0.016493938717834573, - 0.016493938717834257, 1.2519364065950405 )
	);
	const float AgxMinEv = - 12.47393;	const float AgxMaxEv = 4.026069;
	color = LINEAR_SRGB_TO_LINEAR_REC2020 * color;
	color *= toneMappingExposure;
	color = AgXInsetMatrix * color;
	color = max( color, 1e-10 );	color = log2( color );
	color = ( color - AgxMinEv ) / ( AgxMaxEv - AgxMinEv );
	color = clamp( color, 0.0, 1.0 );
	color = agxDefaultContrastApprox( color );
	color = AgXOutsetMatrix * color;
	color = pow( max( vec3( 0.0 ), color ), vec3( 2.2 ) );
	color = LINEAR_REC2020_TO_LINEAR_SRGB * color;
	return color;
}
vec3 CustomToneMapping( vec3 color ) { return color; }`,a2=`#ifdef USE_TRANSMISSION
	material.transmission = transmission;
	material.transmissionAlpha = 1.0;
	material.thickness = thickness;
	material.attenuationDistance = attenuationDistance;
	material.attenuationColor = attenuationColor;
	#ifdef USE_TRANSMISSIONMAP
		material.transmission *= texture2D( transmissionMap, vTransmissionMapUv ).r;
	#endif
	#ifdef USE_THICKNESSMAP
		material.thickness *= texture2D( thicknessMap, vThicknessMapUv ).g;
	#endif
	vec3 pos = vWorldPosition;
	vec3 v = normalize( cameraPosition - pos );
	vec3 n = inverseTransformDirection( normal, viewMatrix );
	vec4 transmitted = getIBLVolumeRefraction(
		n, v, material.roughness, material.diffuseColor, material.specularColor, material.specularF90,
		pos, modelMatrix, viewMatrix, projectionMatrix, material.ior, material.thickness,
		material.attenuationColor, material.attenuationDistance );
	material.transmissionAlpha = mix( material.transmissionAlpha, transmitted.a, material.transmission );
	totalDiffuse = mix( totalDiffuse, transmitted.rgb, material.transmission );
#endif`,l2=`#ifdef USE_TRANSMISSION
	uniform float transmission;
	uniform float thickness;
	uniform float attenuationDistance;
	uniform vec3 attenuationColor;
	#ifdef USE_TRANSMISSIONMAP
		uniform sampler2D transmissionMap;
	#endif
	#ifdef USE_THICKNESSMAP
		uniform sampler2D thicknessMap;
	#endif
	uniform vec2 transmissionSamplerSize;
	uniform sampler2D transmissionSamplerMap;
	uniform mat4 modelMatrix;
	uniform mat4 projectionMatrix;
	varying vec3 vWorldPosition;
	float w0( float a ) {
		return ( 1.0 / 6.0 ) * ( a * ( a * ( - a + 3.0 ) - 3.0 ) + 1.0 );
	}
	float w1( float a ) {
		return ( 1.0 / 6.0 ) * ( a *  a * ( 3.0 * a - 6.0 ) + 4.0 );
	}
	float w2( float a ){
		return ( 1.0 / 6.0 ) * ( a * ( a * ( - 3.0 * a + 3.0 ) + 3.0 ) + 1.0 );
	}
	float w3( float a ) {
		return ( 1.0 / 6.0 ) * ( a * a * a );
	}
	float g0( float a ) {
		return w0( a ) + w1( a );
	}
	float g1( float a ) {
		return w2( a ) + w3( a );
	}
	float h0( float a ) {
		return - 1.0 + w1( a ) / ( w0( a ) + w1( a ) );
	}
	float h1( float a ) {
		return 1.0 + w3( a ) / ( w2( a ) + w3( a ) );
	}
	vec4 bicubic( sampler2D tex, vec2 uv, vec4 texelSize, float lod ) {
		uv = uv * texelSize.zw + 0.5;
		vec2 iuv = floor( uv );
		vec2 fuv = fract( uv );
		float g0x = g0( fuv.x );
		float g1x = g1( fuv.x );
		float h0x = h0( fuv.x );
		float h1x = h1( fuv.x );
		float h0y = h0( fuv.y );
		float h1y = h1( fuv.y );
		vec2 p0 = ( vec2( iuv.x + h0x, iuv.y + h0y ) - 0.5 ) * texelSize.xy;
		vec2 p1 = ( vec2( iuv.x + h1x, iuv.y + h0y ) - 0.5 ) * texelSize.xy;
		vec2 p2 = ( vec2( iuv.x + h0x, iuv.y + h1y ) - 0.5 ) * texelSize.xy;
		vec2 p3 = ( vec2( iuv.x + h1x, iuv.y + h1y ) - 0.5 ) * texelSize.xy;
		return g0( fuv.y ) * ( g0x * textureLod( tex, p0, lod ) + g1x * textureLod( tex, p1, lod ) ) +
			g1( fuv.y ) * ( g0x * textureLod( tex, p2, lod ) + g1x * textureLod( tex, p3, lod ) );
	}
	vec4 textureBicubic( sampler2D sampler, vec2 uv, float lod ) {
		vec2 fLodSize = vec2( textureSize( sampler, int( lod ) ) );
		vec2 cLodSize = vec2( textureSize( sampler, int( lod + 1.0 ) ) );
		vec2 fLodSizeInv = 1.0 / fLodSize;
		vec2 cLodSizeInv = 1.0 / cLodSize;
		vec4 fSample = bicubic( sampler, uv, vec4( fLodSizeInv, fLodSize ), floor( lod ) );
		vec4 cSample = bicubic( sampler, uv, vec4( cLodSizeInv, cLodSize ), ceil( lod ) );
		return mix( fSample, cSample, fract( lod ) );
	}
	vec3 getVolumeTransmissionRay( const in vec3 n, const in vec3 v, const in float thickness, const in float ior, const in mat4 modelMatrix ) {
		vec3 refractionVector = refract( - v, normalize( n ), 1.0 / ior );
		vec3 modelScale;
		modelScale.x = length( vec3( modelMatrix[ 0 ].xyz ) );
		modelScale.y = length( vec3( modelMatrix[ 1 ].xyz ) );
		modelScale.z = length( vec3( modelMatrix[ 2 ].xyz ) );
		return normalize( refractionVector ) * thickness * modelScale;
	}
	float applyIorToRoughness( const in float roughness, const in float ior ) {
		return roughness * clamp( ior * 2.0 - 2.0, 0.0, 1.0 );
	}
	vec4 getTransmissionSample( const in vec2 fragCoord, const in float roughness, const in float ior ) {
		float lod = log2( transmissionSamplerSize.x ) * applyIorToRoughness( roughness, ior );
		return textureBicubic( transmissionSamplerMap, fragCoord.xy, lod );
	}
	vec3 volumeAttenuation( const in float transmissionDistance, const in vec3 attenuationColor, const in float attenuationDistance ) {
		if ( isinf( attenuationDistance ) ) {
			return vec3( 1.0 );
		} else {
			vec3 attenuationCoefficient = -log( attenuationColor ) / attenuationDistance;
			vec3 transmittance = exp( - attenuationCoefficient * transmissionDistance );			return transmittance;
		}
	}
	vec4 getIBLVolumeRefraction( const in vec3 n, const in vec3 v, const in float roughness, const in vec3 diffuseColor,
		const in vec3 specularColor, const in float specularF90, const in vec3 position, const in mat4 modelMatrix,
		const in mat4 viewMatrix, const in mat4 projMatrix, const in float ior, const in float thickness,
		const in vec3 attenuationColor, const in float attenuationDistance ) {
		vec3 transmissionRay = getVolumeTransmissionRay( n, v, thickness, ior, modelMatrix );
		vec3 refractedRayExit = position + transmissionRay;
		vec4 ndcPos = projMatrix * viewMatrix * vec4( refractedRayExit, 1.0 );
		vec2 refractionCoords = ndcPos.xy / ndcPos.w;
		refractionCoords += 1.0;
		refractionCoords /= 2.0;
		vec4 transmittedLight = getTransmissionSample( refractionCoords, roughness, ior );
		vec3 transmittance = diffuseColor * volumeAttenuation( length( transmissionRay ), attenuationColor, attenuationDistance );
		vec3 attenuatedColor = transmittance * transmittedLight.rgb;
		vec3 F = EnvironmentBRDF( n, v, specularColor, specularF90, roughness );
		float transmittanceFactor = ( transmittance.r + transmittance.g + transmittance.b ) / 3.0;
		return vec4( ( 1.0 - F ) * attenuatedColor, 1.0 - ( 1.0 - transmittedLight.a ) * transmittanceFactor );
	}
#endif`,c2=`#if defined( USE_UV ) || defined( USE_ANISOTROPY )
	varying vec2 vUv;
#endif
#ifdef USE_MAP
	varying vec2 vMapUv;
#endif
#ifdef USE_ALPHAMAP
	varying vec2 vAlphaMapUv;
#endif
#ifdef USE_LIGHTMAP
	varying vec2 vLightMapUv;
#endif
#ifdef USE_AOMAP
	varying vec2 vAoMapUv;
#endif
#ifdef USE_BUMPMAP
	varying vec2 vBumpMapUv;
#endif
#ifdef USE_NORMALMAP
	varying vec2 vNormalMapUv;
#endif
#ifdef USE_EMISSIVEMAP
	varying vec2 vEmissiveMapUv;
#endif
#ifdef USE_METALNESSMAP
	varying vec2 vMetalnessMapUv;
#endif
#ifdef USE_ROUGHNESSMAP
	varying vec2 vRoughnessMapUv;
#endif
#ifdef USE_ANISOTROPYMAP
	varying vec2 vAnisotropyMapUv;
#endif
#ifdef USE_CLEARCOATMAP
	varying vec2 vClearcoatMapUv;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	varying vec2 vClearcoatNormalMapUv;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	varying vec2 vClearcoatRoughnessMapUv;
#endif
#ifdef USE_IRIDESCENCEMAP
	varying vec2 vIridescenceMapUv;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	varying vec2 vIridescenceThicknessMapUv;
#endif
#ifdef USE_SHEEN_COLORMAP
	varying vec2 vSheenColorMapUv;
#endif
#ifdef USE_SHEEN_ROUGHNESSMAP
	varying vec2 vSheenRoughnessMapUv;
#endif
#ifdef USE_SPECULARMAP
	varying vec2 vSpecularMapUv;
#endif
#ifdef USE_SPECULAR_COLORMAP
	varying vec2 vSpecularColorMapUv;
#endif
#ifdef USE_SPECULAR_INTENSITYMAP
	varying vec2 vSpecularIntensityMapUv;
#endif
#ifdef USE_TRANSMISSIONMAP
	uniform mat3 transmissionMapTransform;
	varying vec2 vTransmissionMapUv;
#endif
#ifdef USE_THICKNESSMAP
	uniform mat3 thicknessMapTransform;
	varying vec2 vThicknessMapUv;
#endif`,u2=`#if defined( USE_UV ) || defined( USE_ANISOTROPY )
	varying vec2 vUv;
#endif
#ifdef USE_MAP
	uniform mat3 mapTransform;
	varying vec2 vMapUv;
#endif
#ifdef USE_ALPHAMAP
	uniform mat3 alphaMapTransform;
	varying vec2 vAlphaMapUv;
#endif
#ifdef USE_LIGHTMAP
	uniform mat3 lightMapTransform;
	varying vec2 vLightMapUv;
#endif
#ifdef USE_AOMAP
	uniform mat3 aoMapTransform;
	varying vec2 vAoMapUv;
#endif
#ifdef USE_BUMPMAP
	uniform mat3 bumpMapTransform;
	varying vec2 vBumpMapUv;
#endif
#ifdef USE_NORMALMAP
	uniform mat3 normalMapTransform;
	varying vec2 vNormalMapUv;
#endif
#ifdef USE_DISPLACEMENTMAP
	uniform mat3 displacementMapTransform;
	varying vec2 vDisplacementMapUv;
#endif
#ifdef USE_EMISSIVEMAP
	uniform mat3 emissiveMapTransform;
	varying vec2 vEmissiveMapUv;
#endif
#ifdef USE_METALNESSMAP
	uniform mat3 metalnessMapTransform;
	varying vec2 vMetalnessMapUv;
#endif
#ifdef USE_ROUGHNESSMAP
	uniform mat3 roughnessMapTransform;
	varying vec2 vRoughnessMapUv;
#endif
#ifdef USE_ANISOTROPYMAP
	uniform mat3 anisotropyMapTransform;
	varying vec2 vAnisotropyMapUv;
#endif
#ifdef USE_CLEARCOATMAP
	uniform mat3 clearcoatMapTransform;
	varying vec2 vClearcoatMapUv;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	uniform mat3 clearcoatNormalMapTransform;
	varying vec2 vClearcoatNormalMapUv;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	uniform mat3 clearcoatRoughnessMapTransform;
	varying vec2 vClearcoatRoughnessMapUv;
#endif
#ifdef USE_SHEEN_COLORMAP
	uniform mat3 sheenColorMapTransform;
	varying vec2 vSheenColorMapUv;
#endif
#ifdef USE_SHEEN_ROUGHNESSMAP
	uniform mat3 sheenRoughnessMapTransform;
	varying vec2 vSheenRoughnessMapUv;
#endif
#ifdef USE_IRIDESCENCEMAP
	uniform mat3 iridescenceMapTransform;
	varying vec2 vIridescenceMapUv;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	uniform mat3 iridescenceThicknessMapTransform;
	varying vec2 vIridescenceThicknessMapUv;
#endif
#ifdef USE_SPECULARMAP
	uniform mat3 specularMapTransform;
	varying vec2 vSpecularMapUv;
#endif
#ifdef USE_SPECULAR_COLORMAP
	uniform mat3 specularColorMapTransform;
	varying vec2 vSpecularColorMapUv;
#endif
#ifdef USE_SPECULAR_INTENSITYMAP
	uniform mat3 specularIntensityMapTransform;
	varying vec2 vSpecularIntensityMapUv;
#endif
#ifdef USE_TRANSMISSIONMAP
	uniform mat3 transmissionMapTransform;
	varying vec2 vTransmissionMapUv;
#endif
#ifdef USE_THICKNESSMAP
	uniform mat3 thicknessMapTransform;
	varying vec2 vThicknessMapUv;
#endif`,f2=`#if defined( USE_UV ) || defined( USE_ANISOTROPY )
	vUv = vec3( uv, 1 ).xy;
#endif
#ifdef USE_MAP
	vMapUv = ( mapTransform * vec3( MAP_UV, 1 ) ).xy;
#endif
#ifdef USE_ALPHAMAP
	vAlphaMapUv = ( alphaMapTransform * vec3( ALPHAMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_LIGHTMAP
	vLightMapUv = ( lightMapTransform * vec3( LIGHTMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_AOMAP
	vAoMapUv = ( aoMapTransform * vec3( AOMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_BUMPMAP
	vBumpMapUv = ( bumpMapTransform * vec3( BUMPMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_NORMALMAP
	vNormalMapUv = ( normalMapTransform * vec3( NORMALMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_DISPLACEMENTMAP
	vDisplacementMapUv = ( displacementMapTransform * vec3( DISPLACEMENTMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_EMISSIVEMAP
	vEmissiveMapUv = ( emissiveMapTransform * vec3( EMISSIVEMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_METALNESSMAP
	vMetalnessMapUv = ( metalnessMapTransform * vec3( METALNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_ROUGHNESSMAP
	vRoughnessMapUv = ( roughnessMapTransform * vec3( ROUGHNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_ANISOTROPYMAP
	vAnisotropyMapUv = ( anisotropyMapTransform * vec3( ANISOTROPYMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_CLEARCOATMAP
	vClearcoatMapUv = ( clearcoatMapTransform * vec3( CLEARCOATMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	vClearcoatNormalMapUv = ( clearcoatNormalMapTransform * vec3( CLEARCOAT_NORMALMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	vClearcoatRoughnessMapUv = ( clearcoatRoughnessMapTransform * vec3( CLEARCOAT_ROUGHNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_IRIDESCENCEMAP
	vIridescenceMapUv = ( iridescenceMapTransform * vec3( IRIDESCENCEMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	vIridescenceThicknessMapUv = ( iridescenceThicknessMapTransform * vec3( IRIDESCENCE_THICKNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SHEEN_COLORMAP
	vSheenColorMapUv = ( sheenColorMapTransform * vec3( SHEEN_COLORMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SHEEN_ROUGHNESSMAP
	vSheenRoughnessMapUv = ( sheenRoughnessMapTransform * vec3( SHEEN_ROUGHNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SPECULARMAP
	vSpecularMapUv = ( specularMapTransform * vec3( SPECULARMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SPECULAR_COLORMAP
	vSpecularColorMapUv = ( specularColorMapTransform * vec3( SPECULAR_COLORMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SPECULAR_INTENSITYMAP
	vSpecularIntensityMapUv = ( specularIntensityMapTransform * vec3( SPECULAR_INTENSITYMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_TRANSMISSIONMAP
	vTransmissionMapUv = ( transmissionMapTransform * vec3( TRANSMISSIONMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_THICKNESSMAP
	vThicknessMapUv = ( thicknessMapTransform * vec3( THICKNESSMAP_UV, 1 ) ).xy;
#endif`,d2=`#if defined( USE_ENVMAP ) || defined( DISTANCE ) || defined ( USE_SHADOWMAP ) || defined ( USE_TRANSMISSION ) || NUM_SPOT_LIGHT_COORDS > 0
	vec4 worldPosition = vec4( transformed, 1.0 );
	#ifdef USE_BATCHING
		worldPosition = batchingMatrix * worldPosition;
	#endif
	#ifdef USE_INSTANCING
		worldPosition = instanceMatrix * worldPosition;
	#endif
	worldPosition = modelMatrix * worldPosition;
#endif`;const h2=`varying vec2 vUv;
uniform mat3 uvTransform;
void main() {
	vUv = ( uvTransform * vec3( uv, 1 ) ).xy;
	gl_Position = vec4( position.xy, 1.0, 1.0 );
}`,p2=`uniform sampler2D t2D;
uniform float backgroundIntensity;
varying vec2 vUv;
void main() {
	vec4 texColor = texture2D( t2D, vUv );
	#ifdef DECODE_VIDEO_TEXTURE
		texColor = vec4( mix( pow( texColor.rgb * 0.9478672986 + vec3( 0.0521327014 ), vec3( 2.4 ) ), texColor.rgb * 0.0773993808, vec3( lessThanEqual( texColor.rgb, vec3( 0.04045 ) ) ) ), texColor.w );
	#endif
	texColor.rgb *= backgroundIntensity;
	gl_FragColor = texColor;
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,m2=`varying vec3 vWorldDirection;
#include <common>
void main() {
	vWorldDirection = transformDirection( position, modelMatrix );
	#include <begin_vertex>
	#include <project_vertex>
	gl_Position.z = gl_Position.w;
}`,g2=`#ifdef ENVMAP_TYPE_CUBE
	uniform samplerCube envMap;
#elif defined( ENVMAP_TYPE_CUBE_UV )
	uniform sampler2D envMap;
#endif
uniform float flipEnvMap;
uniform float backgroundBlurriness;
uniform float backgroundIntensity;
varying vec3 vWorldDirection;
#include <cube_uv_reflection_fragment>
void main() {
	#ifdef ENVMAP_TYPE_CUBE
		vec4 texColor = textureCube( envMap, vec3( flipEnvMap * vWorldDirection.x, vWorldDirection.yz ) );
	#elif defined( ENVMAP_TYPE_CUBE_UV )
		vec4 texColor = textureCubeUV( envMap, vWorldDirection, backgroundBlurriness );
	#else
		vec4 texColor = vec4( 0.0, 0.0, 0.0, 1.0 );
	#endif
	texColor.rgb *= backgroundIntensity;
	gl_FragColor = texColor;
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,v2=`varying vec3 vWorldDirection;
#include <common>
void main() {
	vWorldDirection = transformDirection( position, modelMatrix );
	#include <begin_vertex>
	#include <project_vertex>
	gl_Position.z = gl_Position.w;
}`,_2=`uniform samplerCube tCube;
uniform float tFlip;
uniform float opacity;
varying vec3 vWorldDirection;
void main() {
	vec4 texColor = textureCube( tCube, vec3( tFlip * vWorldDirection.x, vWorldDirection.yz ) );
	gl_FragColor = texColor;
	gl_FragColor.a *= opacity;
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,x2=`#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
varying vec2 vHighPrecisionZW;
void main() {
	#include <uv_vertex>
	#include <batching_vertex>
	#include <skinbase_vertex>
	#ifdef USE_DISPLACEMENTMAP
		#include <beginnormal_vertex>
		#include <morphnormal_vertex>
		#include <skinnormal_vertex>
	#endif
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vHighPrecisionZW = gl_Position.zw;
}`,y2=`#if DEPTH_PACKING == 3200
	uniform float opacity;
#endif
#include <common>
#include <packing>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
varying vec2 vHighPrecisionZW;
void main() {
	#include <clipping_planes_fragment>
	vec4 diffuseColor = vec4( 1.0 );
	#if DEPTH_PACKING == 3200
		diffuseColor.a = opacity;
	#endif
	#include <map_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <logdepthbuf_fragment>
	float fragCoordZ = 0.5 * vHighPrecisionZW[0] / vHighPrecisionZW[1] + 0.5;
	#if DEPTH_PACKING == 3200
		gl_FragColor = vec4( vec3( 1.0 - fragCoordZ ), opacity );
	#elif DEPTH_PACKING == 3201
		gl_FragColor = packDepthToRGBA( fragCoordZ );
	#endif
}`,S2=`#define DISTANCE
varying vec3 vWorldPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <batching_vertex>
	#include <skinbase_vertex>
	#ifdef USE_DISPLACEMENTMAP
		#include <beginnormal_vertex>
		#include <morphnormal_vertex>
		#include <skinnormal_vertex>
	#endif
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <worldpos_vertex>
	#include <clipping_planes_vertex>
	vWorldPosition = worldPosition.xyz;
}`,E2=`#define DISTANCE
uniform vec3 referencePosition;
uniform float nearDistance;
uniform float farDistance;
varying vec3 vWorldPosition;
#include <common>
#include <packing>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <clipping_planes_pars_fragment>
void main () {
	#include <clipping_planes_fragment>
	vec4 diffuseColor = vec4( 1.0 );
	#include <map_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	float dist = length( vWorldPosition - referencePosition );
	dist = ( dist - nearDistance ) / ( farDistance - nearDistance );
	dist = saturate( dist );
	gl_FragColor = packDepthToRGBA( dist );
}`,M2=`varying vec3 vWorldDirection;
#include <common>
void main() {
	vWorldDirection = transformDirection( position, modelMatrix );
	#include <begin_vertex>
	#include <project_vertex>
}`,w2=`uniform sampler2D tEquirect;
varying vec3 vWorldDirection;
#include <common>
void main() {
	vec3 direction = normalize( vWorldDirection );
	vec2 sampleUV = equirectUv( direction );
	gl_FragColor = texture2D( tEquirect, sampleUV );
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,T2=`uniform float scale;
attribute float lineDistance;
varying float vLineDistance;
#include <common>
#include <uv_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	vLineDistance = scale * lineDistance;
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphcolor_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <fog_vertex>
}`,A2=`uniform vec3 diffuse;
uniform float opacity;
uniform float dashSize;
uniform float totalSize;
varying float vLineDistance;
#include <common>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <fog_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	#include <clipping_planes_fragment>
	if ( mod( vLineDistance, totalSize ) > dashSize ) {
		discard;
	}
	vec3 outgoingLight = vec3( 0.0 );
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	outgoingLight = diffuseColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
}`,b2=`#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <envmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#if defined ( USE_ENVMAP ) || defined ( USE_SKINNING )
		#include <beginnormal_vertex>
		#include <morphnormal_vertex>
		#include <skinbase_vertex>
		#include <skinnormal_vertex>
		#include <defaultnormal_vertex>
	#endif
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <worldpos_vertex>
	#include <envmap_vertex>
	#include <fog_vertex>
}`,C2=`uniform vec3 diffuse;
uniform float opacity;
#ifndef FLAT_SHADED
	varying vec3 vNormal;
#endif
#include <common>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_pars_fragment>
#include <fog_pars_fragment>
#include <specularmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	#include <clipping_planes_fragment>
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <specularmap_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	#ifdef USE_LIGHTMAP
		vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );
		reflectedLight.indirectDiffuse += lightMapTexel.rgb * lightMapIntensity * RECIPROCAL_PI;
	#else
		reflectedLight.indirectDiffuse += vec3( 1.0 );
	#endif
	#include <aomap_fragment>
	reflectedLight.indirectDiffuse *= diffuseColor.rgb;
	vec3 outgoingLight = reflectedLight.indirectDiffuse;
	#include <envmap_fragment>
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,R2=`#define LAMBERT
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <envmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <envmap_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,P2=`#define LAMBERT
uniform vec3 diffuse;
uniform vec3 emissive;
uniform float opacity;
#include <common>
#include <packing>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_pars_fragment>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_lambert_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <specularmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	#include <clipping_planes_fragment>
	vec4 diffuseColor = vec4( diffuse, opacity );
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <specularmap_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_lambert_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + totalEmissiveRadiance;
	#include <envmap_fragment>
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,L2=`#define MATCAP
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <color_pars_vertex>
#include <displacementmap_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <fog_vertex>
	vViewPosition = - mvPosition.xyz;
}`,N2=`#define MATCAP
uniform vec3 diffuse;
uniform float opacity;
uniform sampler2D matcap;
varying vec3 vViewPosition;
#include <common>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <fog_pars_fragment>
#include <normal_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	#include <clipping_planes_fragment>
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	vec3 viewDir = normalize( vViewPosition );
	vec3 x = normalize( vec3( viewDir.z, 0.0, - viewDir.x ) );
	vec3 y = cross( viewDir, x );
	vec2 uv = vec2( dot( x, normal ), dot( y, normal ) ) * 0.495 + 0.5;
	#ifdef USE_MATCAP
		vec4 matcapColor = texture2D( matcap, uv );
	#else
		vec4 matcapColor = vec4( vec3( mix( 0.2, 0.8, uv.y ) ), 1.0 );
	#endif
	vec3 outgoingLight = diffuseColor.rgb * matcapColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,D2=`#define NORMAL
#if defined( FLAT_SHADED ) || defined( USE_BUMPMAP ) || defined( USE_NORMALMAP_TANGENTSPACE )
	varying vec3 vViewPosition;
#endif
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
#if defined( FLAT_SHADED ) || defined( USE_BUMPMAP ) || defined( USE_NORMALMAP_TANGENTSPACE )
	vViewPosition = - mvPosition.xyz;
#endif
}`,I2=`#define NORMAL
uniform float opacity;
#if defined( FLAT_SHADED ) || defined( USE_BUMPMAP ) || defined( USE_NORMALMAP_TANGENTSPACE )
	varying vec3 vViewPosition;
#endif
#include <packing>
#include <uv_pars_fragment>
#include <normal_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	#include <clipping_planes_fragment>
	#include <logdepthbuf_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	gl_FragColor = vec4( packNormalToRGB( normal ), opacity );
	#ifdef OPAQUE
		gl_FragColor.a = 1.0;
	#endif
}`,U2=`#define PHONG
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <envmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <envmap_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,O2=`#define PHONG
uniform vec3 diffuse;
uniform vec3 emissive;
uniform vec3 specular;
uniform float shininess;
uniform float opacity;
#include <common>
#include <packing>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_pars_fragment>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_phong_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <specularmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	#include <clipping_planes_fragment>
	vec4 diffuseColor = vec4( diffuse, opacity );
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <specularmap_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_phong_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + reflectedLight.directSpecular + reflectedLight.indirectSpecular + totalEmissiveRadiance;
	#include <envmap_fragment>
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,F2=`#define STANDARD
varying vec3 vViewPosition;
#ifdef USE_TRANSMISSION
	varying vec3 vWorldPosition;
#endif
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
#ifdef USE_TRANSMISSION
	vWorldPosition = worldPosition.xyz;
#endif
}`,k2=`#define STANDARD
#ifdef PHYSICAL
	#define IOR
	#define USE_SPECULAR
#endif
uniform vec3 diffuse;
uniform vec3 emissive;
uniform float roughness;
uniform float metalness;
uniform float opacity;
#ifdef IOR
	uniform float ior;
#endif
#ifdef USE_SPECULAR
	uniform float specularIntensity;
	uniform vec3 specularColor;
	#ifdef USE_SPECULAR_COLORMAP
		uniform sampler2D specularColorMap;
	#endif
	#ifdef USE_SPECULAR_INTENSITYMAP
		uniform sampler2D specularIntensityMap;
	#endif
#endif
#ifdef USE_CLEARCOAT
	uniform float clearcoat;
	uniform float clearcoatRoughness;
#endif
#ifdef USE_IRIDESCENCE
	uniform float iridescence;
	uniform float iridescenceIOR;
	uniform float iridescenceThicknessMinimum;
	uniform float iridescenceThicknessMaximum;
#endif
#ifdef USE_SHEEN
	uniform vec3 sheenColor;
	uniform float sheenRoughness;
	#ifdef USE_SHEEN_COLORMAP
		uniform sampler2D sheenColorMap;
	#endif
	#ifdef USE_SHEEN_ROUGHNESSMAP
		uniform sampler2D sheenRoughnessMap;
	#endif
#endif
#ifdef USE_ANISOTROPY
	uniform vec2 anisotropyVector;
	#ifdef USE_ANISOTROPYMAP
		uniform sampler2D anisotropyMap;
	#endif
#endif
varying vec3 vViewPosition;
#include <common>
#include <packing>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <iridescence_fragment>
#include <cube_uv_reflection_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_physical_pars_fragment>
#include <fog_pars_fragment>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_physical_pars_fragment>
#include <transmission_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <clearcoat_pars_fragment>
#include <iridescence_pars_fragment>
#include <roughnessmap_pars_fragment>
#include <metalnessmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	#include <clipping_planes_fragment>
	vec4 diffuseColor = vec4( diffuse, opacity );
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <roughnessmap_fragment>
	#include <metalnessmap_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <clearcoat_normal_fragment_begin>
	#include <clearcoat_normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_physical_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;
	vec3 totalSpecular = reflectedLight.directSpecular + reflectedLight.indirectSpecular;
	#include <transmission_fragment>
	vec3 outgoingLight = totalDiffuse + totalSpecular + totalEmissiveRadiance;
	#ifdef USE_SHEEN
		float sheenEnergyComp = 1.0 - 0.157 * max3( material.sheenColor );
		outgoingLight = outgoingLight * sheenEnergyComp + sheenSpecularDirect + sheenSpecularIndirect;
	#endif
	#ifdef USE_CLEARCOAT
		float dotNVcc = saturate( dot( geometryClearcoatNormal, geometryViewDir ) );
		vec3 Fcc = F_Schlick( material.clearcoatF0, material.clearcoatF90, dotNVcc );
		outgoingLight = outgoingLight * ( 1.0 - material.clearcoat * Fcc ) + ( clearcoatSpecularDirect + clearcoatSpecularIndirect ) * material.clearcoat;
	#endif
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,z2=`#define TOON
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,B2=`#define TOON
uniform vec3 diffuse;
uniform vec3 emissive;
uniform float opacity;
#include <common>
#include <packing>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <gradientmap_pars_fragment>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_toon_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	#include <clipping_planes_fragment>
	vec4 diffuseColor = vec4( diffuse, opacity );
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_toon_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + totalEmissiveRadiance;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,H2=`uniform float size;
uniform float scale;
#include <common>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
#ifdef USE_POINTS_UV
	varying vec2 vUv;
	uniform mat3 uvTransform;
#endif
void main() {
	#ifdef USE_POINTS_UV
		vUv = ( uvTransform * vec3( uv, 1 ) ).xy;
	#endif
	#include <color_vertex>
	#include <morphcolor_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <project_vertex>
	gl_PointSize = size;
	#ifdef USE_SIZEATTENUATION
		bool isPerspective = isPerspectiveMatrix( projectionMatrix );
		if ( isPerspective ) gl_PointSize *= ( scale / - mvPosition.z );
	#endif
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <worldpos_vertex>
	#include <fog_vertex>
}`,G2=`uniform vec3 diffuse;
uniform float opacity;
#include <common>
#include <color_pars_fragment>
#include <map_particle_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <fog_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	#include <clipping_planes_fragment>
	vec3 outgoingLight = vec3( 0.0 );
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <logdepthbuf_fragment>
	#include <map_particle_fragment>
	#include <color_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	outgoingLight = diffuseColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
}`,V2=`#include <common>
#include <batching_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <shadowmap_pars_vertex>
void main() {
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <worldpos_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,W2=`uniform vec3 color;
uniform float opacity;
#include <common>
#include <packing>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <logdepthbuf_pars_fragment>
#include <shadowmap_pars_fragment>
#include <shadowmask_pars_fragment>
void main() {
	#include <logdepthbuf_fragment>
	gl_FragColor = vec4( color, opacity * ( 1.0 - getShadowMask() ) );
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
}`,j2=`uniform float rotation;
uniform vec2 center;
#include <common>
#include <uv_pars_vertex>
#include <fog_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	vec4 mvPosition = modelViewMatrix * vec4( 0.0, 0.0, 0.0, 1.0 );
	vec2 scale;
	scale.x = length( vec3( modelMatrix[ 0 ].x, modelMatrix[ 0 ].y, modelMatrix[ 0 ].z ) );
	scale.y = length( vec3( modelMatrix[ 1 ].x, modelMatrix[ 1 ].y, modelMatrix[ 1 ].z ) );
	#ifndef USE_SIZEATTENUATION
		bool isPerspective = isPerspectiveMatrix( projectionMatrix );
		if ( isPerspective ) scale *= - mvPosition.z;
	#endif
	vec2 alignedPosition = ( position.xy - ( center - vec2( 0.5 ) ) ) * scale;
	vec2 rotatedPosition;
	rotatedPosition.x = cos( rotation ) * alignedPosition.x - sin( rotation ) * alignedPosition.y;
	rotatedPosition.y = sin( rotation ) * alignedPosition.x + cos( rotation ) * alignedPosition.y;
	mvPosition.xy += rotatedPosition;
	gl_Position = projectionMatrix * mvPosition;
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <fog_vertex>
}`,X2=`uniform vec3 diffuse;
uniform float opacity;
#include <common>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <fog_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	#include <clipping_planes_fragment>
	vec3 outgoingLight = vec3( 0.0 );
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	outgoingLight = diffuseColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
}`,Ge={alphahash_fragment:pP,alphahash_pars_fragment:mP,alphamap_fragment:gP,alphamap_pars_fragment:vP,alphatest_fragment:_P,alphatest_pars_fragment:xP,aomap_fragment:yP,aomap_pars_fragment:SP,batching_pars_vertex:EP,batching_vertex:MP,begin_vertex:wP,beginnormal_vertex:TP,bsdfs:AP,iridescence_fragment:bP,bumpmap_pars_fragment:CP,clipping_planes_fragment:RP,clipping_planes_pars_fragment:PP,clipping_planes_pars_vertex:LP,clipping_planes_vertex:NP,color_fragment:DP,color_pars_fragment:IP,color_pars_vertex:UP,color_vertex:OP,common:FP,cube_uv_reflection_fragment:kP,defaultnormal_vertex:zP,displacementmap_pars_vertex:BP,displacementmap_vertex:HP,emissivemap_fragment:GP,emissivemap_pars_fragment:VP,colorspace_fragment:WP,colorspace_pars_fragment:jP,envmap_fragment:XP,envmap_common_pars_fragment:$P,envmap_pars_fragment:YP,envmap_pars_vertex:qP,envmap_physical_pars_fragment:aL,envmap_vertex:KP,fog_vertex:ZP,fog_pars_vertex:QP,fog_fragment:JP,fog_pars_fragment:eL,gradientmap_pars_fragment:tL,lightmap_fragment:nL,lightmap_pars_fragment:iL,lights_lambert_fragment:rL,lights_lambert_pars_fragment:sL,lights_pars_begin:oL,lights_toon_fragment:lL,lights_toon_pars_fragment:cL,lights_phong_fragment:uL,lights_phong_pars_fragment:fL,lights_physical_fragment:dL,lights_physical_pars_fragment:hL,lights_fragment_begin:pL,lights_fragment_maps:mL,lights_fragment_end:gL,logdepthbuf_fragment:vL,logdepthbuf_pars_fragment:_L,logdepthbuf_pars_vertex:xL,logdepthbuf_vertex:yL,map_fragment:SL,map_pars_fragment:EL,map_particle_fragment:ML,map_particle_pars_fragment:wL,metalnessmap_fragment:TL,metalnessmap_pars_fragment:AL,morphcolor_vertex:bL,morphnormal_vertex:CL,morphtarget_pars_vertex:RL,morphtarget_vertex:PL,normal_fragment_begin:LL,normal_fragment_maps:NL,normal_pars_fragment:DL,normal_pars_vertex:IL,normal_vertex:UL,normalmap_pars_fragment:OL,clearcoat_normal_fragment_begin:FL,clearcoat_normal_fragment_maps:kL,clearcoat_pars_fragment:zL,iridescence_pars_fragment:BL,opaque_fragment:HL,packing:GL,premultiplied_alpha_fragment:VL,project_vertex:WL,dithering_fragment:jL,dithering_pars_fragment:XL,roughnessmap_fragment:$L,roughnessmap_pars_fragment:YL,shadowmap_pars_fragment:qL,shadowmap_pars_vertex:KL,shadowmap_vertex:ZL,shadowmask_pars_fragment:QL,skinbase_vertex:JL,skinning_pars_vertex:e2,skinning_vertex:t2,skinnormal_vertex:n2,specularmap_fragment:i2,specularmap_pars_fragment:r2,tonemapping_fragment:s2,tonemapping_pars_fragment:o2,transmission_fragment:a2,transmission_pars_fragment:l2,uv_pars_fragment:c2,uv_pars_vertex:u2,uv_vertex:f2,worldpos_vertex:d2,background_vert:h2,background_frag:p2,backgroundCube_vert:m2,backgroundCube_frag:g2,cube_vert:v2,cube_frag:_2,depth_vert:x2,depth_frag:y2,distanceRGBA_vert:S2,distanceRGBA_frag:E2,equirect_vert:M2,equirect_frag:w2,linedashed_vert:T2,linedashed_frag:A2,meshbasic_vert:b2,meshbasic_frag:C2,meshlambert_vert:R2,meshlambert_frag:P2,meshmatcap_vert:L2,meshmatcap_frag:N2,meshnormal_vert:D2,meshnormal_frag:I2,meshphong_vert:U2,meshphong_frag:O2,meshphysical_vert:F2,meshphysical_frag:k2,meshtoon_vert:z2,meshtoon_frag:B2,points_vert:H2,points_frag:G2,shadow_vert:V2,shadow_frag:W2,sprite_vert:j2,sprite_frag:X2},ge={common:{diffuse:{value:new Ke(16777215)},opacity:{value:1},map:{value:null},mapTransform:{value:new Ye},alphaMap:{value:null},alphaMapTransform:{value:new Ye},alphaTest:{value:0}},specularmap:{specularMap:{value:null},specularMapTransform:{value:new Ye}},envmap:{envMap:{value:null},flipEnvMap:{value:-1},reflectivity:{value:1},ior:{value:1.5},refractionRatio:{value:.98}},aomap:{aoMap:{value:null},aoMapIntensity:{value:1},aoMapTransform:{value:new Ye}},lightmap:{lightMap:{value:null},lightMapIntensity:{value:1},lightMapTransform:{value:new Ye}},bumpmap:{bumpMap:{value:null},bumpMapTransform:{value:new Ye},bumpScale:{value:1}},normalmap:{normalMap:{value:null},normalMapTransform:{value:new Ye},normalScale:{value:new ze(1,1)}},displacementmap:{displacementMap:{value:null},displacementMapTransform:{value:new Ye},displacementScale:{value:1},displacementBias:{value:0}},emissivemap:{emissiveMap:{value:null},emissiveMapTransform:{value:new Ye}},metalnessmap:{metalnessMap:{value:null},metalnessMapTransform:{value:new Ye}},roughnessmap:{roughnessMap:{value:null},roughnessMapTransform:{value:new Ye}},gradientmap:{gradientMap:{value:null}},fog:{fogDensity:{value:25e-5},fogNear:{value:1},fogFar:{value:2e3},fogColor:{value:new Ke(16777215)}},lights:{ambientLightColor:{value:[]},lightProbe:{value:[]},directionalLights:{value:[],properties:{direction:{},color:{}}},directionalLightShadows:{value:[],properties:{shadowBias:{},shadowNormalBias:{},shadowRadius:{},shadowMapSize:{}}},directionalShadowMap:{value:[]},directionalShadowMatrix:{value:[]},spotLights:{value:[],properties:{color:{},position:{},direction:{},distance:{},coneCos:{},penumbraCos:{},decay:{}}},spotLightShadows:{value:[],properties:{shadowBias:{},shadowNormalBias:{},shadowRadius:{},shadowMapSize:{}}},spotLightMap:{value:[]},spotShadowMap:{value:[]},spotLightMatrix:{value:[]},pointLights:{value:[],properties:{color:{},position:{},decay:{},distance:{}}},pointLightShadows:{value:[],properties:{shadowBias:{},shadowNormalBias:{},shadowRadius:{},shadowMapSize:{},shadowCameraNear:{},shadowCameraFar:{}}},pointShadowMap:{value:[]},pointShadowMatrix:{value:[]},hemisphereLights:{value:[],properties:{direction:{},skyColor:{},groundColor:{}}},rectAreaLights:{value:[],properties:{color:{},position:{},width:{},height:{}}},ltc_1:{value:null},ltc_2:{value:null}},points:{diffuse:{value:new Ke(16777215)},opacity:{value:1},size:{value:1},scale:{value:1},map:{value:null},alphaMap:{value:null},alphaMapTransform:{value:new Ye},alphaTest:{value:0},uvTransform:{value:new Ye}},sprite:{diffuse:{value:new Ke(16777215)},opacity:{value:1},center:{value:new ze(.5,.5)},rotation:{value:0},map:{value:null},mapTransform:{value:new Ye},alphaMap:{value:null},alphaMapTransform:{value:new Ye},alphaTest:{value:0}}},si={basic:{uniforms:Yt([ge.common,ge.specularmap,ge.envmap,ge.aomap,ge.lightmap,ge.fog]),vertexShader:Ge.meshbasic_vert,fragmentShader:Ge.meshbasic_frag},lambert:{uniforms:Yt([ge.common,ge.specularmap,ge.envmap,ge.aomap,ge.lightmap,ge.emissivemap,ge.bumpmap,ge.normalmap,ge.displacementmap,ge.fog,ge.lights,{emissive:{value:new Ke(0)}}]),vertexShader:Ge.meshlambert_vert,fragmentShader:Ge.meshlambert_frag},phong:{uniforms:Yt([ge.common,ge.specularmap,ge.envmap,ge.aomap,ge.lightmap,ge.emissivemap,ge.bumpmap,ge.normalmap,ge.displacementmap,ge.fog,ge.lights,{emissive:{value:new Ke(0)},specular:{value:new Ke(1118481)},shininess:{value:30}}]),vertexShader:Ge.meshphong_vert,fragmentShader:Ge.meshphong_frag},standard:{uniforms:Yt([ge.common,ge.envmap,ge.aomap,ge.lightmap,ge.emissivemap,ge.bumpmap,ge.normalmap,ge.displacementmap,ge.roughnessmap,ge.metalnessmap,ge.fog,ge.lights,{emissive:{value:new Ke(0)},roughness:{value:1},metalness:{value:0},envMapIntensity:{value:1}}]),vertexShader:Ge.meshphysical_vert,fragmentShader:Ge.meshphysical_frag},toon:{uniforms:Yt([ge.common,ge.aomap,ge.lightmap,ge.emissivemap,ge.bumpmap,ge.normalmap,ge.displacementmap,ge.gradientmap,ge.fog,ge.lights,{emissive:{value:new Ke(0)}}]),vertexShader:Ge.meshtoon_vert,fragmentShader:Ge.meshtoon_frag},matcap:{uniforms:Yt([ge.common,ge.bumpmap,ge.normalmap,ge.displacementmap,ge.fog,{matcap:{value:null}}]),vertexShader:Ge.meshmatcap_vert,fragmentShader:Ge.meshmatcap_frag},points:{uniforms:Yt([ge.points,ge.fog]),vertexShader:Ge.points_vert,fragmentShader:Ge.points_frag},dashed:{uniforms:Yt([ge.common,ge.fog,{scale:{value:1},dashSize:{value:1},totalSize:{value:2}}]),vertexShader:Ge.linedashed_vert,fragmentShader:Ge.linedashed_frag},depth:{uniforms:Yt([ge.common,ge.displacementmap]),vertexShader:Ge.depth_vert,fragmentShader:Ge.depth_frag},normal:{uniforms:Yt([ge.common,ge.bumpmap,ge.normalmap,ge.displacementmap,{opacity:{value:1}}]),vertexShader:Ge.meshnormal_vert,fragmentShader:Ge.meshnormal_frag},sprite:{uniforms:Yt([ge.sprite,ge.fog]),vertexShader:Ge.sprite_vert,fragmentShader:Ge.sprite_frag},background:{uniforms:{uvTransform:{value:new Ye},t2D:{value:null},backgroundIntensity:{value:1}},vertexShader:Ge.background_vert,fragmentShader:Ge.background_frag},backgroundCube:{uniforms:{envMap:{value:null},flipEnvMap:{value:-1},backgroundBlurriness:{value:0},backgroundIntensity:{value:1}},vertexShader:Ge.backgroundCube_vert,fragmentShader:Ge.backgroundCube_frag},cube:{uniforms:{tCube:{value:null},tFlip:{value:-1},opacity:{value:1}},vertexShader:Ge.cube_vert,fragmentShader:Ge.cube_frag},equirect:{uniforms:{tEquirect:{value:null}},vertexShader:Ge.equirect_vert,fragmentShader:Ge.equirect_frag},distanceRGBA:{uniforms:Yt([ge.common,ge.displacementmap,{referencePosition:{value:new B},nearDistance:{value:1},farDistance:{value:1e3}}]),vertexShader:Ge.distanceRGBA_vert,fragmentShader:Ge.distanceRGBA_frag},shadow:{uniforms:Yt([ge.lights,ge.fog,{color:{value:new Ke(0)},opacity:{value:1}}]),vertexShader:Ge.shadow_vert,fragmentShader:Ge.shadow_frag}};si.physical={uniforms:Yt([si.standard.uniforms,{clearcoat:{value:0},clearcoatMap:{value:null},clearcoatMapTransform:{value:new Ye},clearcoatNormalMap:{value:null},clearcoatNormalMapTransform:{value:new Ye},clearcoatNormalScale:{value:new ze(1,1)},clearcoatRoughness:{value:0},clearcoatRoughnessMap:{value:null},clearcoatRoughnessMapTransform:{value:new Ye},iridescence:{value:0},iridescenceMap:{value:null},iridescenceMapTransform:{value:new Ye},iridescenceIOR:{value:1.3},iridescenceThicknessMinimum:{value:100},iridescenceThicknessMaximum:{value:400},iridescenceThicknessMap:{value:null},iridescenceThicknessMapTransform:{value:new Ye},sheen:{value:0},sheenColor:{value:new Ke(0)},sheenColorMap:{value:null},sheenColorMapTransform:{value:new Ye},sheenRoughness:{value:1},sheenRoughnessMap:{value:null},sheenRoughnessMapTransform:{value:new Ye},transmission:{value:0},transmissionMap:{value:null},transmissionMapTransform:{value:new Ye},transmissionSamplerSize:{value:new ze},transmissionSamplerMap:{value:null},thickness:{value:0},thicknessMap:{value:null},thicknessMapTransform:{value:new Ye},attenuationDistance:{value:0},attenuationColor:{value:new Ke(0)},specularColor:{value:new Ke(1,1,1)},specularColorMap:{value:null},specularColorMapTransform:{value:new Ye},specularIntensity:{value:1},specularIntensityMap:{value:null},specularIntensityMapTransform:{value:new Ye},anisotropyVector:{value:new ze},anisotropyMap:{value:null},anisotropyMapTransform:{value:new Ye}}]),vertexShader:Ge.meshphysical_vert,fragmentShader:Ge.meshphysical_frag};const ic={r:0,b:0,g:0};function $2(t,e,n,i,r,s,o){const a=new Ke(0);let l=s===!0?0:1,c,f,h=null,u=0,p=null;function v(m,d){let x=!1,_=d.isScene===!0?d.background:null;_&&_.isTexture&&(_=(d.backgroundBlurriness>0?n:e).get(_)),_===null?g(a,l):_&&_.isColor&&(g(_,1),x=!0);const S=t.xr.getEnvironmentBlendMode();S==="additive"?i.buffers.color.setClear(0,0,0,1,o):S==="alpha-blend"&&i.buffers.color.setClear(0,0,0,0,o),(t.autoClear||x)&&t.clear(t.autoClearColor,t.autoClearDepth,t.autoClearStencil),_&&(_.isCubeTexture||_.mapping===Bu)?(f===void 0&&(f=new Pi(new al(1,1,1),new xs({name:"BackgroundCubeMaterial",uniforms:Oo(si.backgroundCube.uniforms),vertexShader:si.backgroundCube.vertexShader,fragmentShader:si.backgroundCube.fragmentShader,side:hn,depthTest:!1,depthWrite:!1,fog:!1})),f.geometry.deleteAttribute("normal"),f.geometry.deleteAttribute("uv"),f.onBeforeRender=function(A,E,y){this.matrixWorld.copyPosition(y.matrixWorld)},Object.defineProperty(f.material,"envMap",{get:function(){return this.uniforms.envMap.value}}),r.update(f)),f.material.uniforms.envMap.value=_,f.material.uniforms.flipEnvMap.value=_.isCubeTexture&&_.isRenderTargetTexture===!1?-1:1,f.material.uniforms.backgroundBlurriness.value=d.backgroundBlurriness,f.material.uniforms.backgroundIntensity.value=d.backgroundIntensity,f.material.toneMapped=st.getTransfer(_.colorSpace)!==ct,(h!==_||u!==_.version||p!==t.toneMapping)&&(f.material.needsUpdate=!0,h=_,u=_.version,p=t.toneMapping),f.layers.enableAll(),m.unshift(f,f.geometry,f.material,0,0,null)):_&&_.isTexture&&(c===void 0&&(c=new Pi(new am(2,2),new xs({name:"BackgroundMaterial",uniforms:Oo(si.background.uniforms),vertexShader:si.background.vertexShader,fragmentShader:si.background.fragmentShader,side:Cr,depthTest:!1,depthWrite:!1,fog:!1})),c.geometry.deleteAttribute("normal"),Object.defineProperty(c.material,"map",{get:function(){return this.uniforms.t2D.value}}),r.update(c)),c.material.uniforms.t2D.value=_,c.material.uniforms.backgroundIntensity.value=d.backgroundIntensity,c.material.toneMapped=st.getTransfer(_.colorSpace)!==ct,_.matrixAutoUpdate===!0&&_.updateMatrix(),c.material.uniforms.uvTransform.value.copy(_.matrix),(h!==_||u!==_.version||p!==t.toneMapping)&&(c.material.needsUpdate=!0,h=_,u=_.version,p=t.toneMapping),c.layers.enableAll(),m.unshift(c,c.geometry,c.material,0,0,null))}function g(m,d){m.getRGB(ic,pE(t)),i.buffers.color.setClear(ic.r,ic.g,ic.b,d,o)}return{getClearColor:function(){return a},setClearColor:function(m,d=1){a.set(m),l=d,g(a,l)},getClearAlpha:function(){return l},setClearAlpha:function(m){l=m,g(a,l)},render:v}}function Y2(t,e,n,i){const r=t.getParameter(t.MAX_VERTEX_ATTRIBS),s=i.isWebGL2?null:e.get("OES_vertex_array_object"),o=i.isWebGL2||s!==null,a={},l=m(null);let c=l,f=!1;function h(L,k,V,Z,N){let z=!1;if(o){const W=g(Z,V,k);c!==W&&(c=W,p(c.object)),z=d(L,Z,V,N),z&&x(L,Z,V,N)}else{const W=k.wireframe===!0;(c.geometry!==Z.id||c.program!==V.id||c.wireframe!==W)&&(c.geometry=Z.id,c.program=V.id,c.wireframe=W,z=!0)}N!==null&&n.update(N,t.ELEMENT_ARRAY_BUFFER),(z||f)&&(f=!1,D(L,k,V,Z),N!==null&&t.bindBuffer(t.ELEMENT_ARRAY_BUFFER,n.get(N).buffer))}function u(){return i.isWebGL2?t.createVertexArray():s.createVertexArrayOES()}function p(L){return i.isWebGL2?t.bindVertexArray(L):s.bindVertexArrayOES(L)}function v(L){return i.isWebGL2?t.deleteVertexArray(L):s.deleteVertexArrayOES(L)}function g(L,k,V){const Z=V.wireframe===!0;let N=a[L.id];N===void 0&&(N={},a[L.id]=N);let z=N[k.id];z===void 0&&(z={},N[k.id]=z);let W=z[Z];return W===void 0&&(W=m(u()),z[Z]=W),W}function m(L){const k=[],V=[],Z=[];for(let N=0;N<r;N++)k[N]=0,V[N]=0,Z[N]=0;return{geometry:null,program:null,wireframe:!1,newAttributes:k,enabledAttributes:V,attributeDivisors:Z,object:L,attributes:{},index:null}}function d(L,k,V,Z){const N=c.attributes,z=k.attributes;let W=0;const ee=V.getAttributes();for(const ne in ee)if(ee[ne].location>=0){const X=N[ne];let J=z[ne];if(J===void 0&&(ne==="instanceMatrix"&&L.instanceMatrix&&(J=L.instanceMatrix),ne==="instanceColor"&&L.instanceColor&&(J=L.instanceColor)),X===void 0||X.attribute!==J||J&&X.data!==J.data)return!0;W++}return c.attributesNum!==W||c.index!==Z}function x(L,k,V,Z){const N={},z=k.attributes;let W=0;const ee=V.getAttributes();for(const ne in ee)if(ee[ne].location>=0){let X=z[ne];X===void 0&&(ne==="instanceMatrix"&&L.instanceMatrix&&(X=L.instanceMatrix),ne==="instanceColor"&&L.instanceColor&&(X=L.instanceColor));const J={};J.attribute=X,X&&X.data&&(J.data=X.data),N[ne]=J,W++}c.attributes=N,c.attributesNum=W,c.index=Z}function _(){const L=c.newAttributes;for(let k=0,V=L.length;k<V;k++)L[k]=0}function S(L){A(L,0)}function A(L,k){const V=c.newAttributes,Z=c.enabledAttributes,N=c.attributeDivisors;V[L]=1,Z[L]===0&&(t.enableVertexAttribArray(L),Z[L]=1),N[L]!==k&&((i.isWebGL2?t:e.get("ANGLE_instanced_arrays"))[i.isWebGL2?"vertexAttribDivisor":"vertexAttribDivisorANGLE"](L,k),N[L]=k)}function E(){const L=c.newAttributes,k=c.enabledAttributes;for(let V=0,Z=k.length;V<Z;V++)k[V]!==L[V]&&(t.disableVertexAttribArray(V),k[V]=0)}function y(L,k,V,Z,N,z,W){W===!0?t.vertexAttribIPointer(L,k,V,N,z):t.vertexAttribPointer(L,k,V,Z,N,z)}function D(L,k,V,Z){if(i.isWebGL2===!1&&(L.isInstancedMesh||Z.isInstancedBufferGeometry)&&e.get("ANGLE_instanced_arrays")===null)return;_();const N=Z.attributes,z=V.getAttributes(),W=k.defaultAttributeValues;for(const ee in z){const ne=z[ee];if(ne.location>=0){let O=N[ee];if(O===void 0&&(ee==="instanceMatrix"&&L.instanceMatrix&&(O=L.instanceMatrix),ee==="instanceColor"&&L.instanceColor&&(O=L.instanceColor)),O!==void 0){const X=O.normalized,J=O.itemSize,ie=n.get(O);if(ie===void 0)continue;const te=ie.buffer,pe=ie.type,xe=ie.bytesPerElement,_e=i.isWebGL2===!0&&(pe===t.INT||pe===t.UNSIGNED_INT||O.gpuType===qS);if(O.isInterleavedBufferAttribute){const Ie=O.data,j=Ie.stride,Oe=O.offset;if(Ie.isInstancedInterleavedBuffer){for(let Ee=0;Ee<ne.locationSize;Ee++)A(ne.location+Ee,Ie.meshPerAttribute);L.isInstancedMesh!==!0&&Z._maxInstanceCount===void 0&&(Z._maxInstanceCount=Ie.meshPerAttribute*Ie.count)}else for(let Ee=0;Ee<ne.locationSize;Ee++)S(ne.location+Ee);t.bindBuffer(t.ARRAY_BUFFER,te);for(let Ee=0;Ee<ne.locationSize;Ee++)y(ne.location+Ee,J/ne.locationSize,pe,X,j*xe,(Oe+J/ne.locationSize*Ee)*xe,_e)}else{if(O.isInstancedBufferAttribute){for(let Ie=0;Ie<ne.locationSize;Ie++)A(ne.location+Ie,O.meshPerAttribute);L.isInstancedMesh!==!0&&Z._maxInstanceCount===void 0&&(Z._maxInstanceCount=O.meshPerAttribute*O.count)}else for(let Ie=0;Ie<ne.locationSize;Ie++)S(ne.location+Ie);t.bindBuffer(t.ARRAY_BUFFER,te);for(let Ie=0;Ie<ne.locationSize;Ie++)y(ne.location+Ie,J/ne.locationSize,pe,X,J*xe,J/ne.locationSize*Ie*xe,_e)}}else if(W!==void 0){const X=W[ee];if(X!==void 0)switch(X.length){case 2:t.vertexAttrib2fv(ne.location,X);break;case 3:t.vertexAttrib3fv(ne.location,X);break;case 4:t.vertexAttrib4fv(ne.location,X);break;default:t.vertexAttrib1fv(ne.location,X)}}}}E()}function M(){F();for(const L in a){const k=a[L];for(const V in k){const Z=k[V];for(const N in Z)v(Z[N].object),delete Z[N];delete k[V]}delete a[L]}}function T(L){if(a[L.id]===void 0)return;const k=a[L.id];for(const V in k){const Z=k[V];for(const N in Z)v(Z[N].object),delete Z[N];delete k[V]}delete a[L.id]}function H(L){for(const k in a){const V=a[k];if(V[L.id]===void 0)continue;const Z=V[L.id];for(const N in Z)v(Z[N].object),delete Z[N];delete V[L.id]}}function F(){Q(),f=!0,c!==l&&(c=l,p(c.object))}function Q(){l.geometry=null,l.program=null,l.wireframe=!1}return{setup:h,reset:F,resetDefaultState:Q,dispose:M,releaseStatesOfGeometry:T,releaseStatesOfProgram:H,initAttributes:_,enableAttribute:S,disableUnusedAttributes:E}}function q2(t,e,n,i){const r=i.isWebGL2;let s;function o(f){s=f}function a(f,h){t.drawArrays(s,f,h),n.update(h,s,1)}function l(f,h,u){if(u===0)return;let p,v;if(r)p=t,v="drawArraysInstanced";else if(p=e.get("ANGLE_instanced_arrays"),v="drawArraysInstancedANGLE",p===null){console.error("THREE.WebGLBufferRenderer: using THREE.InstancedBufferGeometry but hardware does not support extension ANGLE_instanced_arrays.");return}p[v](s,f,h,u),n.update(h,s,u)}function c(f,h,u){if(u===0)return;const p=e.get("WEBGL_multi_draw");if(p===null)for(let v=0;v<u;v++)this.render(f[v],h[v]);else{p.multiDrawArraysWEBGL(s,f,0,h,0,u);let v=0;for(let g=0;g<u;g++)v+=h[g];n.update(v,s,1)}}this.setMode=o,this.render=a,this.renderInstances=l,this.renderMultiDraw=c}function K2(t,e,n){let i;function r(){if(i!==void 0)return i;if(e.has("EXT_texture_filter_anisotropic")===!0){const y=e.get("EXT_texture_filter_anisotropic");i=t.getParameter(y.MAX_TEXTURE_MAX_ANISOTROPY_EXT)}else i=0;return i}function s(y){if(y==="highp"){if(t.getShaderPrecisionFormat(t.VERTEX_SHADER,t.HIGH_FLOAT).precision>0&&t.getShaderPrecisionFormat(t.FRAGMENT_SHADER,t.HIGH_FLOAT).precision>0)return"highp";y="mediump"}return y==="mediump"&&t.getShaderPrecisionFormat(t.VERTEX_SHADER,t.MEDIUM_FLOAT).precision>0&&t.getShaderPrecisionFormat(t.FRAGMENT_SHADER,t.MEDIUM_FLOAT).precision>0?"mediump":"lowp"}const o=typeof WebGL2RenderingContext<"u"&&t.constructor.name==="WebGL2RenderingContext";let a=n.precision!==void 0?n.precision:"highp";const l=s(a);l!==a&&(console.warn("THREE.WebGLRenderer:",a,"not supported, using",l,"instead."),a=l);const c=o||e.has("WEBGL_draw_buffers"),f=n.logarithmicDepthBuffer===!0,h=t.getParameter(t.MAX_TEXTURE_IMAGE_UNITS),u=t.getParameter(t.MAX_VERTEX_TEXTURE_IMAGE_UNITS),p=t.getParameter(t.MAX_TEXTURE_SIZE),v=t.getParameter(t.MAX_CUBE_MAP_TEXTURE_SIZE),g=t.getParameter(t.MAX_VERTEX_ATTRIBS),m=t.getParameter(t.MAX_VERTEX_UNIFORM_VECTORS),d=t.getParameter(t.MAX_VARYING_VECTORS),x=t.getParameter(t.MAX_FRAGMENT_UNIFORM_VECTORS),_=u>0,S=o||e.has("OES_texture_float"),A=_&&S,E=o?t.getParameter(t.MAX_SAMPLES):0;return{isWebGL2:o,drawBuffers:c,getMaxAnisotropy:r,getMaxPrecision:s,precision:a,logarithmicDepthBuffer:f,maxTextures:h,maxVertexTextures:u,maxTextureSize:p,maxCubemapSize:v,maxAttributes:g,maxVertexUniforms:m,maxVaryings:d,maxFragmentUniforms:x,vertexTextures:_,floatFragmentTextures:S,floatVertexTextures:A,maxSamples:E}}function Z2(t){const e=this;let n=null,i=0,r=!1,s=!1;const o=new tr,a=new Ye,l={value:null,needsUpdate:!1};this.uniform=l,this.numPlanes=0,this.numIntersection=0,this.init=function(h,u){const p=h.length!==0||u||i!==0||r;return r=u,i=h.length,p},this.beginShadows=function(){s=!0,f(null)},this.endShadows=function(){s=!1},this.setGlobalState=function(h,u){n=f(h,u,0)},this.setState=function(h,u,p){const v=h.clippingPlanes,g=h.clipIntersection,m=h.clipShadows,d=t.get(h);if(!r||v===null||v.length===0||s&&!m)s?f(null):c();else{const x=s?0:i,_=x*4;let S=d.clippingState||null;l.value=S,S=f(v,u,_,p);for(let A=0;A!==_;++A)S[A]=n[A];d.clippingState=S,this.numIntersection=g?this.numPlanes:0,this.numPlanes+=x}};function c(){l.value!==n&&(l.value=n,l.needsUpdate=i>0),e.numPlanes=i,e.numIntersection=0}function f(h,u,p,v){const g=h!==null?h.length:0;let m=null;if(g!==0){if(m=l.value,v!==!0||m===null){const d=p+g*4,x=u.matrixWorldInverse;a.getNormalMatrix(x),(m===null||m.length<d)&&(m=new Float32Array(d));for(let _=0,S=p;_!==g;++_,S+=4)o.copy(h[_]).applyMatrix4(x,a),o.normal.toArray(m,S),m[S+3]=o.constant}l.value=m,l.needsUpdate=!0}return e.numPlanes=g,e.numIntersection=0,m}}function Q2(t){let e=new WeakMap;function n(o,a){return a===bh?o.mapping=Do:a===Ch&&(o.mapping=Io),o}function i(o){if(o&&o.isTexture){const a=o.mapping;if(a===bh||a===Ch)if(e.has(o)){const l=e.get(o).texture;return n(l,o.mapping)}else{const l=o.image;if(l&&l.height>0){const c=new uP(l.height/2);return c.fromEquirectangularTexture(t,o),e.set(o,c),o.addEventListener("dispose",r),n(c.texture,o.mapping)}else return null}}return o}function r(o){const a=o.target;a.removeEventListener("dispose",r);const l=e.get(a);l!==void 0&&(e.delete(a),l.dispose())}function s(){e=new WeakMap}return{get:i,dispose:s}}class _E extends mE{constructor(e=-1,n=1,i=1,r=-1,s=.1,o=2e3){super(),this.isOrthographicCamera=!0,this.type="OrthographicCamera",this.zoom=1,this.view=null,this.left=e,this.right=n,this.top=i,this.bottom=r,this.near=s,this.far=o,this.updateProjectionMatrix()}copy(e,n){return super.copy(e,n),this.left=e.left,this.right=e.right,this.top=e.top,this.bottom=e.bottom,this.near=e.near,this.far=e.far,this.zoom=e.zoom,this.view=e.view===null?null:Object.assign({},e.view),this}setViewOffset(e,n,i,r,s,o){this.view===null&&(this.view={enabled:!0,fullWidth:1,fullHeight:1,offsetX:0,offsetY:0,width:1,height:1}),this.view.enabled=!0,this.view.fullWidth=e,this.view.fullHeight=n,this.view.offsetX=i,this.view.offsetY=r,this.view.width=s,this.view.height=o,this.updateProjectionMatrix()}clearViewOffset(){this.view!==null&&(this.view.enabled=!1),this.updateProjectionMatrix()}updateProjectionMatrix(){const e=(this.right-this.left)/(2*this.zoom),n=(this.top-this.bottom)/(2*this.zoom),i=(this.right+this.left)/2,r=(this.top+this.bottom)/2;let s=i-e,o=i+e,a=r+n,l=r-n;if(this.view!==null&&this.view.enabled){const c=(this.right-this.left)/this.view.fullWidth/this.zoom,f=(this.top-this.bottom)/this.view.fullHeight/this.zoom;s+=c*this.view.offsetX,o=s+c*this.view.width,a-=f*this.view.offsetY,l=a-f*this.view.height}this.projectionMatrix.makeOrthographic(s,o,a,l,this.near,this.far,this.coordinateSystem),this.projectionMatrixInverse.copy(this.projectionMatrix).invert()}toJSON(e){const n=super.toJSON(e);return n.object.zoom=this.zoom,n.object.left=this.left,n.object.right=this.right,n.object.top=this.top,n.object.bottom=this.bottom,n.object.near=this.near,n.object.far=this.far,this.view!==null&&(n.object.view=Object.assign({},this.view)),n}}const lo=4,f_=[.125,.215,.35,.446,.526,.582],Zr=20,fd=new _E,d_=new Ke;let dd=null,hd=0,pd=0;const Yr=(1+Math.sqrt(5))/2,Xs=1/Yr,h_=[new B(1,1,1),new B(-1,1,1),new B(1,1,-1),new B(-1,1,-1),new B(0,Yr,Xs),new B(0,Yr,-Xs),new B(Xs,0,Yr),new B(-Xs,0,Yr),new B(Yr,Xs,0),new B(-Yr,Xs,0)];class p_{constructor(e){this._renderer=e,this._pingPongRenderTarget=null,this._lodMax=0,this._cubeSize=0,this._lodPlanes=[],this._sizeLods=[],this._sigmas=[],this._blurMaterial=null,this._cubemapMaterial=null,this._equirectMaterial=null,this._compileMaterial(this._blurMaterial)}fromScene(e,n=0,i=.1,r=100){dd=this._renderer.getRenderTarget(),hd=this._renderer.getActiveCubeFace(),pd=this._renderer.getActiveMipmapLevel(),this._setSize(256);const s=this._allocateTargets();return s.depthBuffer=!0,this._sceneToCubeUV(e,i,r,s),n>0&&this._blur(s,0,0,n),this._applyPMREM(s),this._cleanup(s),s}fromEquirectangular(e,n=null){return this._fromTexture(e,n)}fromCubemap(e,n=null){return this._fromTexture(e,n)}compileCubemapShader(){this._cubemapMaterial===null&&(this._cubemapMaterial=v_(),this._compileMaterial(this._cubemapMaterial))}compileEquirectangularShader(){this._equirectMaterial===null&&(this._equirectMaterial=g_(),this._compileMaterial(this._equirectMaterial))}dispose(){this._dispose(),this._cubemapMaterial!==null&&this._cubemapMaterial.dispose(),this._equirectMaterial!==null&&this._equirectMaterial.dispose()}_setSize(e){this._lodMax=Math.floor(Math.log2(e)),this._cubeSize=Math.pow(2,this._lodMax)}_dispose(){this._blurMaterial!==null&&this._blurMaterial.dispose(),this._pingPongRenderTarget!==null&&this._pingPongRenderTarget.dispose();for(let e=0;e<this._lodPlanes.length;e++)this._lodPlanes[e].dispose()}_cleanup(e){this._renderer.setRenderTarget(dd,hd,pd),e.scissorTest=!1,rc(e,0,0,e.width,e.height)}_fromTexture(e,n){e.mapping===Do||e.mapping===Io?this._setSize(e.image.length===0?16:e.image[0].width||e.image[0].image.width):this._setSize(e.image.width/4),dd=this._renderer.getRenderTarget(),hd=this._renderer.getActiveCubeFace(),pd=this._renderer.getActiveMipmapLevel();const i=n||this._allocateTargets();return this._textureToCubeUV(e,i),this._applyPMREM(i),this._cleanup(i),i}_allocateTargets(){const e=3*Math.max(this._cubeSize,112),n=4*this._cubeSize,i={magFilter:Ln,minFilter:Ln,generateMipmaps:!1,type:Ka,format:$n,colorSpace:Bi,depthBuffer:!1},r=m_(e,n,i);if(this._pingPongRenderTarget===null||this._pingPongRenderTarget.width!==e||this._pingPongRenderTarget.height!==n){this._pingPongRenderTarget!==null&&this._dispose(),this._pingPongRenderTarget=m_(e,n,i);const{_lodMax:s}=this;({sizeLods:this._sizeLods,lodPlanes:this._lodPlanes,sigmas:this._sigmas}=J2(s)),this._blurMaterial=eN(s,e,n)}return r}_compileMaterial(e){const n=new Pi(this._lodPlanes[0],e);this._renderer.compile(n,fd)}_sceneToCubeUV(e,n,i,r){const a=new Nn(90,1,n,i),l=[1,-1,1,1,1,1],c=[1,1,1,-1,-1,-1],f=this._renderer,h=f.autoClear,u=f.toneMapping;f.getClearColor(d_),f.toneMapping=Sr,f.autoClear=!1;const p=new fE({name:"PMREM.Background",side:hn,depthWrite:!1,depthTest:!1}),v=new Pi(new al,p);let g=!1;const m=e.background;m?m.isColor&&(p.color.copy(m),e.background=null,g=!0):(p.color.copy(d_),g=!0);for(let d=0;d<6;d++){const x=d%3;x===0?(a.up.set(0,l[d],0),a.lookAt(c[d],0,0)):x===1?(a.up.set(0,0,l[d]),a.lookAt(0,c[d],0)):(a.up.set(0,l[d],0),a.lookAt(0,0,c[d]));const _=this._cubeSize;rc(r,x*_,d>2?_:0,_,_),f.setRenderTarget(r),g&&f.render(v,a),f.render(e,a)}v.geometry.dispose(),v.material.dispose(),f.toneMapping=u,f.autoClear=h,e.background=m}_textureToCubeUV(e,n){const i=this._renderer,r=e.mapping===Do||e.mapping===Io;r?(this._cubemapMaterial===null&&(this._cubemapMaterial=v_()),this._cubemapMaterial.uniforms.flipEnvMap.value=e.isRenderTargetTexture===!1?-1:1):this._equirectMaterial===null&&(this._equirectMaterial=g_());const s=r?this._cubemapMaterial:this._equirectMaterial,o=new Pi(this._lodPlanes[0],s),a=s.uniforms;a.envMap.value=e;const l=this._cubeSize;rc(n,0,0,3*l,2*l),i.setRenderTarget(n),i.render(o,fd)}_applyPMREM(e){const n=this._renderer,i=n.autoClear;n.autoClear=!1;for(let r=1;r<this._lodPlanes.length;r++){const s=Math.sqrt(this._sigmas[r]*this._sigmas[r]-this._sigmas[r-1]*this._sigmas[r-1]),o=h_[(r-1)%h_.length];this._blur(e,r-1,r,s,o)}n.autoClear=i}_blur(e,n,i,r,s){const o=this._pingPongRenderTarget;this._halfBlur(e,o,n,i,r,"latitudinal",s),this._halfBlur(o,e,i,i,r,"longitudinal",s)}_halfBlur(e,n,i,r,s,o,a){const l=this._renderer,c=this._blurMaterial;o!=="latitudinal"&&o!=="longitudinal"&&console.error("blur direction must be either latitudinal or longitudinal!");const f=3,h=new Pi(this._lodPlanes[r],c),u=c.uniforms,p=this._sizeLods[i]-1,v=isFinite(s)?Math.PI/(2*p):2*Math.PI/(2*Zr-1),g=s/v,m=isFinite(s)?1+Math.floor(f*g):Zr;m>Zr&&console.warn(`sigmaRadians, ${s}, is too large and will clip, as it requested ${m} samples when the maximum is set to ${Zr}`);const d=[];let x=0;for(let y=0;y<Zr;++y){const D=y/g,M=Math.exp(-D*D/2);d.push(M),y===0?x+=M:y<m&&(x+=2*M)}for(let y=0;y<d.length;y++)d[y]=d[y]/x;u.envMap.value=e.texture,u.samples.value=m,u.weights.value=d,u.latitudinal.value=o==="latitudinal",a&&(u.poleAxis.value=a);const{_lodMax:_}=this;u.dTheta.value=v,u.mipInt.value=_-i;const S=this._sizeLods[r],A=3*S*(r>_-lo?r-_+lo:0),E=4*(this._cubeSize-S);rc(n,A,E,3*S,2*S),l.setRenderTarget(n),l.render(h,fd)}}function J2(t){const e=[],n=[],i=[];let r=t;const s=t-lo+1+f_.length;for(let o=0;o<s;o++){const a=Math.pow(2,r);n.push(a);let l=1/a;o>t-lo?l=f_[o-t+lo-1]:o===0&&(l=0),i.push(l);const c=1/(a-2),f=-c,h=1+c,u=[f,f,h,f,h,h,f,f,h,h,f,h],p=6,v=6,g=3,m=2,d=1,x=new Float32Array(g*v*p),_=new Float32Array(m*v*p),S=new Float32Array(d*v*p);for(let E=0;E<p;E++){const y=E%3*2/3-1,D=E>2?0:-1,M=[y,D,0,y+2/3,D,0,y+2/3,D+1,0,y,D,0,y+2/3,D+1,0,y,D+1,0];x.set(M,g*v*E),_.set(u,m*v*E);const T=[E,E,E,E,E,E];S.set(T,d*v*E)}const A=new Jn;A.setAttribute("position",new En(x,g)),A.setAttribute("uv",new En(_,m)),A.setAttribute("faceIndex",new En(S,d)),e.push(A),r>lo&&r--}return{lodPlanes:e,sizeLods:n,sigmas:i}}function m_(t,e,n){const i=new _s(t,e,n);return i.texture.mapping=Bu,i.texture.name="PMREM.cubeUv",i.scissorTest=!0,i}function rc(t,e,n,i,r){t.viewport.set(e,n,i,r),t.scissor.set(e,n,i,r)}function eN(t,e,n){const i=new Float32Array(Zr),r=new B(0,1,0);return new xs({name:"SphericalGaussianBlur",defines:{n:Zr,CUBEUV_TEXEL_WIDTH:1/e,CUBEUV_TEXEL_HEIGHT:1/n,CUBEUV_MAX_MIP:`${t}.0`},uniforms:{envMap:{value:null},samples:{value:1},weights:{value:i},latitudinal:{value:!1},dTheta:{value:0},mipInt:{value:0},poleAxis:{value:r}},vertexShader:lm(),fragmentShader:`

			precision mediump float;
			precision mediump int;

			varying vec3 vOutputDirection;

			uniform sampler2D envMap;
			uniform int samples;
			uniform float weights[ n ];
			uniform bool latitudinal;
			uniform float dTheta;
			uniform float mipInt;
			uniform vec3 poleAxis;

			#define ENVMAP_TYPE_CUBE_UV
			#include <cube_uv_reflection_fragment>

			vec3 getSample( float theta, vec3 axis ) {

				float cosTheta = cos( theta );
				// Rodrigues' axis-angle rotation
				vec3 sampleDirection = vOutputDirection * cosTheta
					+ cross( axis, vOutputDirection ) * sin( theta )
					+ axis * dot( axis, vOutputDirection ) * ( 1.0 - cosTheta );

				return bilinearCubeUV( envMap, sampleDirection, mipInt );

			}

			void main() {

				vec3 axis = latitudinal ? poleAxis : cross( poleAxis, vOutputDirection );

				if ( all( equal( axis, vec3( 0.0 ) ) ) ) {

					axis = vec3( vOutputDirection.z, 0.0, - vOutputDirection.x );

				}

				axis = normalize( axis );

				gl_FragColor = vec4( 0.0, 0.0, 0.0, 1.0 );
				gl_FragColor.rgb += weights[ 0 ] * getSample( 0.0, axis );

				for ( int i = 1; i < n; i++ ) {

					if ( i >= samples ) {

						break;

					}

					float theta = dTheta * float( i );
					gl_FragColor.rgb += weights[ i ] * getSample( -1.0 * theta, axis );
					gl_FragColor.rgb += weights[ i ] * getSample( theta, axis );

				}

			}
		`,blending:yr,depthTest:!1,depthWrite:!1})}function g_(){return new xs({name:"EquirectangularToCubeUV",uniforms:{envMap:{value:null}},vertexShader:lm(),fragmentShader:`

			precision mediump float;
			precision mediump int;

			varying vec3 vOutputDirection;

			uniform sampler2D envMap;

			#include <common>

			void main() {

				vec3 outputDirection = normalize( vOutputDirection );
				vec2 uv = equirectUv( outputDirection );

				gl_FragColor = vec4( texture2D ( envMap, uv ).rgb, 1.0 );

			}
		`,blending:yr,depthTest:!1,depthWrite:!1})}function v_(){return new xs({name:"CubemapToCubeUV",uniforms:{envMap:{value:null},flipEnvMap:{value:-1}},vertexShader:lm(),fragmentShader:`

			precision mediump float;
			precision mediump int;

			uniform float flipEnvMap;

			varying vec3 vOutputDirection;

			uniform samplerCube envMap;

			void main() {

				gl_FragColor = textureCube( envMap, vec3( flipEnvMap * vOutputDirection.x, vOutputDirection.yz ) );

			}
		`,blending:yr,depthTest:!1,depthWrite:!1})}function lm(){return`

		precision mediump float;
		precision mediump int;

		attribute float faceIndex;

		varying vec3 vOutputDirection;

		// RH coordinate system; PMREM face-indexing convention
		vec3 getDirection( vec2 uv, float face ) {

			uv = 2.0 * uv - 1.0;

			vec3 direction = vec3( uv, 1.0 );

			if ( face == 0.0 ) {

				direction = direction.zyx; // ( 1, v, u ) pos x

			} else if ( face == 1.0 ) {

				direction = direction.xzy;
				direction.xz *= -1.0; // ( -u, 1, -v ) pos y

			} else if ( face == 2.0 ) {

				direction.x *= -1.0; // ( -u, v, 1 ) pos z

			} else if ( face == 3.0 ) {

				direction = direction.zyx;
				direction.xz *= -1.0; // ( -1, v, -u ) neg x

			} else if ( face == 4.0 ) {

				direction = direction.xzy;
				direction.xy *= -1.0; // ( -u, -1, v ) neg y

			} else if ( face == 5.0 ) {

				direction.z *= -1.0; // ( u, v, -1 ) neg z

			}

			return direction;

		}

		void main() {

			vOutputDirection = getDirection( uv, faceIndex );
			gl_Position = vec4( position, 1.0 );

		}
	`}function tN(t){let e=new WeakMap,n=null;function i(a){if(a&&a.isTexture){const l=a.mapping,c=l===bh||l===Ch,f=l===Do||l===Io;if(c||f)if(a.isRenderTargetTexture&&a.needsPMREMUpdate===!0){a.needsPMREMUpdate=!1;let h=e.get(a);return n===null&&(n=new p_(t)),h=c?n.fromEquirectangular(a,h):n.fromCubemap(a,h),e.set(a,h),h.texture}else{if(e.has(a))return e.get(a).texture;{const h=a.image;if(c&&h&&h.height>0||f&&h&&r(h)){n===null&&(n=new p_(t));const u=c?n.fromEquirectangular(a):n.fromCubemap(a);return e.set(a,u),a.addEventListener("dispose",s),u.texture}else return null}}}return a}function r(a){let l=0;const c=6;for(let f=0;f<c;f++)a[f]!==void 0&&l++;return l===c}function s(a){const l=a.target;l.removeEventListener("dispose",s);const c=e.get(l);c!==void 0&&(e.delete(l),c.dispose())}function o(){e=new WeakMap,n!==null&&(n.dispose(),n=null)}return{get:i,dispose:o}}function nN(t){const e={};function n(i){if(e[i]!==void 0)return e[i];let r;switch(i){case"WEBGL_depth_texture":r=t.getExtension("WEBGL_depth_texture")||t.getExtension("MOZ_WEBGL_depth_texture")||t.getExtension("WEBKIT_WEBGL_depth_texture");break;case"EXT_texture_filter_anisotropic":r=t.getExtension("EXT_texture_filter_anisotropic")||t.getExtension("MOZ_EXT_texture_filter_anisotropic")||t.getExtension("WEBKIT_EXT_texture_filter_anisotropic");break;case"WEBGL_compressed_texture_s3tc":r=t.getExtension("WEBGL_compressed_texture_s3tc")||t.getExtension("MOZ_WEBGL_compressed_texture_s3tc")||t.getExtension("WEBKIT_WEBGL_compressed_texture_s3tc");break;case"WEBGL_compressed_texture_pvrtc":r=t.getExtension("WEBGL_compressed_texture_pvrtc")||t.getExtension("WEBKIT_WEBGL_compressed_texture_pvrtc");break;default:r=t.getExtension(i)}return e[i]=r,r}return{has:function(i){return n(i)!==null},init:function(i){i.isWebGL2?(n("EXT_color_buffer_float"),n("WEBGL_clip_cull_distance")):(n("WEBGL_depth_texture"),n("OES_texture_float"),n("OES_texture_half_float"),n("OES_texture_half_float_linear"),n("OES_standard_derivatives"),n("OES_element_index_uint"),n("OES_vertex_array_object"),n("ANGLE_instanced_arrays")),n("OES_texture_float_linear"),n("EXT_color_buffer_half_float"),n("WEBGL_multisampled_render_to_texture")},get:function(i){const r=n(i);return r===null&&console.warn("THREE.WebGLRenderer: "+i+" extension not supported."),r}}}function iN(t,e,n,i){const r={},s=new WeakMap;function o(h){const u=h.target;u.index!==null&&e.remove(u.index);for(const v in u.attributes)e.remove(u.attributes[v]);for(const v in u.morphAttributes){const g=u.morphAttributes[v];for(let m=0,d=g.length;m<d;m++)e.remove(g[m])}u.removeEventListener("dispose",o),delete r[u.id];const p=s.get(u);p&&(e.remove(p),s.delete(u)),i.releaseStatesOfGeometry(u),u.isInstancedBufferGeometry===!0&&delete u._maxInstanceCount,n.memory.geometries--}function a(h,u){return r[u.id]===!0||(u.addEventListener("dispose",o),r[u.id]=!0,n.memory.geometries++),u}function l(h){const u=h.attributes;for(const v in u)e.update(u[v],t.ARRAY_BUFFER);const p=h.morphAttributes;for(const v in p){const g=p[v];for(let m=0,d=g.length;m<d;m++)e.update(g[m],t.ARRAY_BUFFER)}}function c(h){const u=[],p=h.index,v=h.attributes.position;let g=0;if(p!==null){const x=p.array;g=p.version;for(let _=0,S=x.length;_<S;_+=3){const A=x[_+0],E=x[_+1],y=x[_+2];u.push(A,E,E,y,y,A)}}else if(v!==void 0){const x=v.array;g=v.version;for(let _=0,S=x.length/3-1;_<S;_+=3){const A=_+0,E=_+1,y=_+2;u.push(A,E,E,y,y,A)}}else return;const m=new(sE(u)?hE:dE)(u,1);m.version=g;const d=s.get(h);d&&e.remove(d),s.set(h,m)}function f(h){const u=s.get(h);if(u){const p=h.index;p!==null&&u.version<p.version&&c(h)}else c(h);return s.get(h)}return{get:a,update:l,getWireframeAttribute:f}}function rN(t,e,n,i){const r=i.isWebGL2;let s;function o(p){s=p}let a,l;function c(p){a=p.type,l=p.bytesPerElement}function f(p,v){t.drawElements(s,v,a,p*l),n.update(v,s,1)}function h(p,v,g){if(g===0)return;let m,d;if(r)m=t,d="drawElementsInstanced";else if(m=e.get("ANGLE_instanced_arrays"),d="drawElementsInstancedANGLE",m===null){console.error("THREE.WebGLIndexedBufferRenderer: using THREE.InstancedBufferGeometry but hardware does not support extension ANGLE_instanced_arrays.");return}m[d](s,v,a,p*l,g),n.update(v,s,g)}function u(p,v,g){if(g===0)return;const m=e.get("WEBGL_multi_draw");if(m===null)for(let d=0;d<g;d++)this.render(p[d]/l,v[d]);else{m.multiDrawElementsWEBGL(s,v,0,a,p,0,g);let d=0;for(let x=0;x<g;x++)d+=v[x];n.update(d,s,1)}}this.setMode=o,this.setIndex=c,this.render=f,this.renderInstances=h,this.renderMultiDraw=u}function sN(t){const e={geometries:0,textures:0},n={frame:0,calls:0,triangles:0,points:0,lines:0};function i(s,o,a){switch(n.calls++,o){case t.TRIANGLES:n.triangles+=a*(s/3);break;case t.LINES:n.lines+=a*(s/2);break;case t.LINE_STRIP:n.lines+=a*(s-1);break;case t.LINE_LOOP:n.lines+=a*s;break;case t.POINTS:n.points+=a*s;break;default:console.error("THREE.WebGLInfo: Unknown draw mode:",o);break}}function r(){n.calls=0,n.triangles=0,n.points=0,n.lines=0}return{memory:e,render:n,programs:null,autoReset:!0,reset:r,update:i}}function oN(t,e){return t[0]-e[0]}function aN(t,e){return Math.abs(e[1])-Math.abs(t[1])}function lN(t,e,n){const i={},r=new Float32Array(8),s=new WeakMap,o=new Dt,a=[];for(let c=0;c<8;c++)a[c]=[c,0];function l(c,f,h){const u=c.morphTargetInfluences;if(e.isWebGL2===!0){const v=f.morphAttributes.position||f.morphAttributes.normal||f.morphAttributes.color,g=v!==void 0?v.length:0;let m=s.get(f);if(m===void 0||m.count!==g){let k=function(){Q.dispose(),s.delete(f),f.removeEventListener("dispose",k)};var p=k;m!==void 0&&m.texture.dispose();const _=f.morphAttributes.position!==void 0,S=f.morphAttributes.normal!==void 0,A=f.morphAttributes.color!==void 0,E=f.morphAttributes.position||[],y=f.morphAttributes.normal||[],D=f.morphAttributes.color||[];let M=0;_===!0&&(M=1),S===!0&&(M=2),A===!0&&(M=3);let T=f.attributes.position.count*M,H=1;T>e.maxTextureSize&&(H=Math.ceil(T/e.maxTextureSize),T=e.maxTextureSize);const F=new Float32Array(T*H*4*g),Q=new lE(F,T,H,g);Q.type=cr,Q.needsUpdate=!0;const L=M*4;for(let V=0;V<g;V++){const Z=E[V],N=y[V],z=D[V],W=T*H*4*V;for(let ee=0;ee<Z.count;ee++){const ne=ee*L;_===!0&&(o.fromBufferAttribute(Z,ee),F[W+ne+0]=o.x,F[W+ne+1]=o.y,F[W+ne+2]=o.z,F[W+ne+3]=0),S===!0&&(o.fromBufferAttribute(N,ee),F[W+ne+4]=o.x,F[W+ne+5]=o.y,F[W+ne+6]=o.z,F[W+ne+7]=0),A===!0&&(o.fromBufferAttribute(z,ee),F[W+ne+8]=o.x,F[W+ne+9]=o.y,F[W+ne+10]=o.z,F[W+ne+11]=z.itemSize===4?o.w:1)}}m={count:g,texture:Q,size:new ze(T,H)},s.set(f,m),f.addEventListener("dispose",k)}let d=0;for(let _=0;_<u.length;_++)d+=u[_];const x=f.morphTargetsRelative?1:1-d;h.getUniforms().setValue(t,"morphTargetBaseInfluence",x),h.getUniforms().setValue(t,"morphTargetInfluences",u),h.getUniforms().setValue(t,"morphTargetsTexture",m.texture,n),h.getUniforms().setValue(t,"morphTargetsTextureSize",m.size)}else{const v=u===void 0?0:u.length;let g=i[f.id];if(g===void 0||g.length!==v){g=[];for(let S=0;S<v;S++)g[S]=[S,0];i[f.id]=g}for(let S=0;S<v;S++){const A=g[S];A[0]=S,A[1]=u[S]}g.sort(aN);for(let S=0;S<8;S++)S<v&&g[S][1]?(a[S][0]=g[S][0],a[S][1]=g[S][1]):(a[S][0]=Number.MAX_SAFE_INTEGER,a[S][1]=0);a.sort(oN);const m=f.morphAttributes.position,d=f.morphAttributes.normal;let x=0;for(let S=0;S<8;S++){const A=a[S],E=A[0],y=A[1];E!==Number.MAX_SAFE_INTEGER&&y?(m&&f.getAttribute("morphTarget"+S)!==m[E]&&f.setAttribute("morphTarget"+S,m[E]),d&&f.getAttribute("morphNormal"+S)!==d[E]&&f.setAttribute("morphNormal"+S,d[E]),r[S]=y,x+=y):(m&&f.hasAttribute("morphTarget"+S)===!0&&f.deleteAttribute("morphTarget"+S),d&&f.hasAttribute("morphNormal"+S)===!0&&f.deleteAttribute("morphNormal"+S),r[S]=0)}const _=f.morphTargetsRelative?1:1-x;h.getUniforms().setValue(t,"morphTargetBaseInfluence",_),h.getUniforms().setValue(t,"morphTargetInfluences",r)}}return{update:l}}function cN(t,e,n,i){let r=new WeakMap;function s(l){const c=i.render.frame,f=l.geometry,h=e.get(l,f);if(r.get(h)!==c&&(e.update(h),r.set(h,c)),l.isInstancedMesh&&(l.hasEventListener("dispose",a)===!1&&l.addEventListener("dispose",a),r.get(l)!==c&&(n.update(l.instanceMatrix,t.ARRAY_BUFFER),l.instanceColor!==null&&n.update(l.instanceColor,t.ARRAY_BUFFER),r.set(l,c))),l.isSkinnedMesh){const u=l.skeleton;r.get(u)!==c&&(u.update(),r.set(u,c))}return h}function o(){r=new WeakMap}function a(l){const c=l.target;c.removeEventListener("dispose",a),n.remove(c.instanceMatrix),c.instanceColor!==null&&n.remove(c.instanceColor)}return{update:s,dispose:o}}class xE extends Sn{constructor(e,n,i,r,s,o,a,l,c,f){if(f=f!==void 0?f:as,f!==as&&f!==Uo)throw new Error("DepthTexture format must be either THREE.DepthFormat or THREE.DepthStencilFormat");i===void 0&&f===as&&(i=lr),i===void 0&&f===Uo&&(i=os),super(null,r,s,o,a,l,f,i,c),this.isDepthTexture=!0,this.image={width:e,height:n},this.magFilter=a!==void 0?a:Kt,this.minFilter=l!==void 0?l:Kt,this.flipY=!1,this.generateMipmaps=!1,this.compareFunction=null}copy(e){return super.copy(e),this.compareFunction=e.compareFunction,this}toJSON(e){const n=super.toJSON(e);return this.compareFunction!==null&&(n.compareFunction=this.compareFunction),n}}const yE=new Sn,SE=new xE(1,1);SE.compareFunction=rE;const EE=new lE,ME=new $R,wE=new gE,__=[],x_=[],y_=new Float32Array(16),S_=new Float32Array(9),E_=new Float32Array(4);function Vo(t,e,n){const i=t[0];if(i<=0||i>0)return t;const r=e*n;let s=__[r];if(s===void 0&&(s=new Float32Array(r),__[r]=s),e!==0){i.toArray(s,0);for(let o=1,a=0;o!==e;++o)a+=n,t[o].toArray(s,a)}return s}function At(t,e){if(t.length!==e.length)return!1;for(let n=0,i=t.length;n<i;n++)if(t[n]!==e[n])return!1;return!0}function bt(t,e){for(let n=0,i=e.length;n<i;n++)t[n]=e[n]}function Wu(t,e){let n=x_[e];n===void 0&&(n=new Int32Array(e),x_[e]=n);for(let i=0;i!==e;++i)n[i]=t.allocateTextureUnit();return n}function uN(t,e){const n=this.cache;n[0]!==e&&(t.uniform1f(this.addr,e),n[0]=e)}function fN(t,e){const n=this.cache;if(e.x!==void 0)(n[0]!==e.x||n[1]!==e.y)&&(t.uniform2f(this.addr,e.x,e.y),n[0]=e.x,n[1]=e.y);else{if(At(n,e))return;t.uniform2fv(this.addr,e),bt(n,e)}}function dN(t,e){const n=this.cache;if(e.x!==void 0)(n[0]!==e.x||n[1]!==e.y||n[2]!==e.z)&&(t.uniform3f(this.addr,e.x,e.y,e.z),n[0]=e.x,n[1]=e.y,n[2]=e.z);else if(e.r!==void 0)(n[0]!==e.r||n[1]!==e.g||n[2]!==e.b)&&(t.uniform3f(this.addr,e.r,e.g,e.b),n[0]=e.r,n[1]=e.g,n[2]=e.b);else{if(At(n,e))return;t.uniform3fv(this.addr,e),bt(n,e)}}function hN(t,e){const n=this.cache;if(e.x!==void 0)(n[0]!==e.x||n[1]!==e.y||n[2]!==e.z||n[3]!==e.w)&&(t.uniform4f(this.addr,e.x,e.y,e.z,e.w),n[0]=e.x,n[1]=e.y,n[2]=e.z,n[3]=e.w);else{if(At(n,e))return;t.uniform4fv(this.addr,e),bt(n,e)}}function pN(t,e){const n=this.cache,i=e.elements;if(i===void 0){if(At(n,e))return;t.uniformMatrix2fv(this.addr,!1,e),bt(n,e)}else{if(At(n,i))return;E_.set(i),t.uniformMatrix2fv(this.addr,!1,E_),bt(n,i)}}function mN(t,e){const n=this.cache,i=e.elements;if(i===void 0){if(At(n,e))return;t.uniformMatrix3fv(this.addr,!1,e),bt(n,e)}else{if(At(n,i))return;S_.set(i),t.uniformMatrix3fv(this.addr,!1,S_),bt(n,i)}}function gN(t,e){const n=this.cache,i=e.elements;if(i===void 0){if(At(n,e))return;t.uniformMatrix4fv(this.addr,!1,e),bt(n,e)}else{if(At(n,i))return;y_.set(i),t.uniformMatrix4fv(this.addr,!1,y_),bt(n,i)}}function vN(t,e){const n=this.cache;n[0]!==e&&(t.uniform1i(this.addr,e),n[0]=e)}function _N(t,e){const n=this.cache;if(e.x!==void 0)(n[0]!==e.x||n[1]!==e.y)&&(t.uniform2i(this.addr,e.x,e.y),n[0]=e.x,n[1]=e.y);else{if(At(n,e))return;t.uniform2iv(this.addr,e),bt(n,e)}}function xN(t,e){const n=this.cache;if(e.x!==void 0)(n[0]!==e.x||n[1]!==e.y||n[2]!==e.z)&&(t.uniform3i(this.addr,e.x,e.y,e.z),n[0]=e.x,n[1]=e.y,n[2]=e.z);else{if(At(n,e))return;t.uniform3iv(this.addr,e),bt(n,e)}}function yN(t,e){const n=this.cache;if(e.x!==void 0)(n[0]!==e.x||n[1]!==e.y||n[2]!==e.z||n[3]!==e.w)&&(t.uniform4i(this.addr,e.x,e.y,e.z,e.w),n[0]=e.x,n[1]=e.y,n[2]=e.z,n[3]=e.w);else{if(At(n,e))return;t.uniform4iv(this.addr,e),bt(n,e)}}function SN(t,e){const n=this.cache;n[0]!==e&&(t.uniform1ui(this.addr,e),n[0]=e)}function EN(t,e){const n=this.cache;if(e.x!==void 0)(n[0]!==e.x||n[1]!==e.y)&&(t.uniform2ui(this.addr,e.x,e.y),n[0]=e.x,n[1]=e.y);else{if(At(n,e))return;t.uniform2uiv(this.addr,e),bt(n,e)}}function MN(t,e){const n=this.cache;if(e.x!==void 0)(n[0]!==e.x||n[1]!==e.y||n[2]!==e.z)&&(t.uniform3ui(this.addr,e.x,e.y,e.z),n[0]=e.x,n[1]=e.y,n[2]=e.z);else{if(At(n,e))return;t.uniform3uiv(this.addr,e),bt(n,e)}}function wN(t,e){const n=this.cache;if(e.x!==void 0)(n[0]!==e.x||n[1]!==e.y||n[2]!==e.z||n[3]!==e.w)&&(t.uniform4ui(this.addr,e.x,e.y,e.z,e.w),n[0]=e.x,n[1]=e.y,n[2]=e.z,n[3]=e.w);else{if(At(n,e))return;t.uniform4uiv(this.addr,e),bt(n,e)}}function TN(t,e,n){const i=this.cache,r=n.allocateTextureUnit();i[0]!==r&&(t.uniform1i(this.addr,r),i[0]=r);const s=this.type===t.SAMPLER_2D_SHADOW?SE:yE;n.setTexture2D(e||s,r)}function AN(t,e,n){const i=this.cache,r=n.allocateTextureUnit();i[0]!==r&&(t.uniform1i(this.addr,r),i[0]=r),n.setTexture3D(e||ME,r)}function bN(t,e,n){const i=this.cache,r=n.allocateTextureUnit();i[0]!==r&&(t.uniform1i(this.addr,r),i[0]=r),n.setTextureCube(e||wE,r)}function CN(t,e,n){const i=this.cache,r=n.allocateTextureUnit();i[0]!==r&&(t.uniform1i(this.addr,r),i[0]=r),n.setTexture2DArray(e||EE,r)}function RN(t){switch(t){case 5126:return uN;case 35664:return fN;case 35665:return dN;case 35666:return hN;case 35674:return pN;case 35675:return mN;case 35676:return gN;case 5124:case 35670:return vN;case 35667:case 35671:return _N;case 35668:case 35672:return xN;case 35669:case 35673:return yN;case 5125:return SN;case 36294:return EN;case 36295:return MN;case 36296:return wN;case 35678:case 36198:case 36298:case 36306:case 35682:return TN;case 35679:case 36299:case 36307:return AN;case 35680:case 36300:case 36308:case 36293:return bN;case 36289:case 36303:case 36311:case 36292:return CN}}function PN(t,e){t.uniform1fv(this.addr,e)}function LN(t,e){const n=Vo(e,this.size,2);t.uniform2fv(this.addr,n)}function NN(t,e){const n=Vo(e,this.size,3);t.uniform3fv(this.addr,n)}function DN(t,e){const n=Vo(e,this.size,4);t.uniform4fv(this.addr,n)}function IN(t,e){const n=Vo(e,this.size,4);t.uniformMatrix2fv(this.addr,!1,n)}function UN(t,e){const n=Vo(e,this.size,9);t.uniformMatrix3fv(this.addr,!1,n)}function ON(t,e){const n=Vo(e,this.size,16);t.uniformMatrix4fv(this.addr,!1,n)}function FN(t,e){t.uniform1iv(this.addr,e)}function kN(t,e){t.uniform2iv(this.addr,e)}function zN(t,e){t.uniform3iv(this.addr,e)}function BN(t,e){t.uniform4iv(this.addr,e)}function HN(t,e){t.uniform1uiv(this.addr,e)}function GN(t,e){t.uniform2uiv(this.addr,e)}function VN(t,e){t.uniform3uiv(this.addr,e)}function WN(t,e){t.uniform4uiv(this.addr,e)}function jN(t,e,n){const i=this.cache,r=e.length,s=Wu(n,r);At(i,s)||(t.uniform1iv(this.addr,s),bt(i,s));for(let o=0;o!==r;++o)n.setTexture2D(e[o]||yE,s[o])}function XN(t,e,n){const i=this.cache,r=e.length,s=Wu(n,r);At(i,s)||(t.uniform1iv(this.addr,s),bt(i,s));for(let o=0;o!==r;++o)n.setTexture3D(e[o]||ME,s[o])}function $N(t,e,n){const i=this.cache,r=e.length,s=Wu(n,r);At(i,s)||(t.uniform1iv(this.addr,s),bt(i,s));for(let o=0;o!==r;++o)n.setTextureCube(e[o]||wE,s[o])}function YN(t,e,n){const i=this.cache,r=e.length,s=Wu(n,r);At(i,s)||(t.uniform1iv(this.addr,s),bt(i,s));for(let o=0;o!==r;++o)n.setTexture2DArray(e[o]||EE,s[o])}function qN(t){switch(t){case 5126:return PN;case 35664:return LN;case 35665:return NN;case 35666:return DN;case 35674:return IN;case 35675:return UN;case 35676:return ON;case 5124:case 35670:return FN;case 35667:case 35671:return kN;case 35668:case 35672:return zN;case 35669:case 35673:return BN;case 5125:return HN;case 36294:return GN;case 36295:return VN;case 36296:return WN;case 35678:case 36198:case 36298:case 36306:case 35682:return jN;case 35679:case 36299:case 36307:return XN;case 35680:case 36300:case 36308:case 36293:return $N;case 36289:case 36303:case 36311:case 36292:return YN}}class KN{constructor(e,n,i){this.id=e,this.addr=i,this.cache=[],this.type=n.type,this.setValue=RN(n.type)}}class ZN{constructor(e,n,i){this.id=e,this.addr=i,this.cache=[],this.type=n.type,this.size=n.size,this.setValue=qN(n.type)}}class QN{constructor(e){this.id=e,this.seq=[],this.map={}}setValue(e,n,i){const r=this.seq;for(let s=0,o=r.length;s!==o;++s){const a=r[s];a.setValue(e,n[a.id],i)}}}const md=/(\w+)(\])?(\[|\.)?/g;function M_(t,e){t.seq.push(e),t.map[e.id]=e}function JN(t,e,n){const i=t.name,r=i.length;for(md.lastIndex=0;;){const s=md.exec(i),o=md.lastIndex;let a=s[1];const l=s[2]==="]",c=s[3];if(l&&(a=a|0),c===void 0||c==="["&&o+2===r){M_(n,c===void 0?new KN(a,t,e):new ZN(a,t,e));break}else{let h=n.map[a];h===void 0&&(h=new QN(a),M_(n,h)),n=h}}}class wc{constructor(e,n){this.seq=[],this.map={};const i=e.getProgramParameter(n,e.ACTIVE_UNIFORMS);for(let r=0;r<i;++r){const s=e.getActiveUniform(n,r),o=e.getUniformLocation(n,s.name);JN(s,o,this)}}setValue(e,n,i,r){const s=this.map[n];s!==void 0&&s.setValue(e,i,r)}setOptional(e,n,i){const r=n[i];r!==void 0&&this.setValue(e,i,r)}static upload(e,n,i,r){for(let s=0,o=n.length;s!==o;++s){const a=n[s],l=i[a.id];l.needsUpdate!==!1&&a.setValue(e,l.value,r)}}static seqWithValue(e,n){const i=[];for(let r=0,s=e.length;r!==s;++r){const o=e[r];o.id in n&&i.push(o)}return i}}function w_(t,e,n){const i=t.createShader(e);return t.shaderSource(i,n),t.compileShader(i),i}const eD=37297;let tD=0;function nD(t,e){const n=t.split(`
`),i=[],r=Math.max(e-6,0),s=Math.min(e+6,n.length);for(let o=r;o<s;o++){const a=o+1;i.push(`${a===e?">":" "} ${a}: ${n[o]}`)}return i.join(`
`)}function iD(t){const e=st.getPrimaries(st.workingColorSpace),n=st.getPrimaries(t);let i;switch(e===n?i="":e===cu&&n===lu?i="LinearDisplayP3ToLinearSRGB":e===lu&&n===cu&&(i="LinearSRGBToLinearDisplayP3"),t){case Bi:case Hu:return[i,"LinearTransferOETF"];case Nt:case rm:return[i,"sRGBTransferOETF"];default:return console.warn("THREE.WebGLProgram: Unsupported color space:",t),[i,"LinearTransferOETF"]}}function T_(t,e,n){const i=t.getShaderParameter(e,t.COMPILE_STATUS),r=t.getShaderInfoLog(e).trim();if(i&&r==="")return"";const s=/ERROR: 0:(\d+)/.exec(r);if(s){const o=parseInt(s[1]);return n.toUpperCase()+`

`+r+`

`+nD(t.getShaderSource(e),o)}else return r}function rD(t,e){const n=iD(e);return`vec4 ${t}( vec4 value ) { return ${n[0]}( ${n[1]}( value ) ); }`}function sD(t,e){let n;switch(e){case mR:n="Linear";break;case gR:n="Reinhard";break;case vR:n="OptimizedCineon";break;case _R:n="ACESFilmic";break;case yR:n="AgX";break;case xR:n="Custom";break;default:console.warn("THREE.WebGLProgram: Unsupported toneMapping:",e),n="Linear"}return"vec3 "+t+"( vec3 color ) { return "+n+"ToneMapping( color ); }"}function oD(t){return[t.extensionDerivatives||t.envMapCubeUVHeight||t.bumpMap||t.normalMapTangentSpace||t.clearcoatNormalMap||t.flatShading||t.shaderID==="physical"?"#extension GL_OES_standard_derivatives : enable":"",(t.extensionFragDepth||t.logarithmicDepthBuffer)&&t.rendererExtensionFragDepth?"#extension GL_EXT_frag_depth : enable":"",t.extensionDrawBuffers&&t.rendererExtensionDrawBuffers?"#extension GL_EXT_draw_buffers : require":"",(t.extensionShaderTextureLOD||t.envMap||t.transmission)&&t.rendererExtensionShaderTextureLod?"#extension GL_EXT_shader_texture_lod : enable":""].filter(co).join(`
`)}function aD(t){return[t.extensionClipCullDistance?"#extension GL_ANGLE_clip_cull_distance : require":""].filter(co).join(`
`)}function lD(t){const e=[];for(const n in t){const i=t[n];i!==!1&&e.push("#define "+n+" "+i)}return e.join(`
`)}function cD(t,e){const n={},i=t.getProgramParameter(e,t.ACTIVE_ATTRIBUTES);for(let r=0;r<i;r++){const s=t.getActiveAttrib(e,r),o=s.name;let a=1;s.type===t.FLOAT_MAT2&&(a=2),s.type===t.FLOAT_MAT3&&(a=3),s.type===t.FLOAT_MAT4&&(a=4),n[o]={type:s.type,location:t.getAttribLocation(e,o),locationSize:a}}return n}function co(t){return t!==""}function A_(t,e){const n=e.numSpotLightShadows+e.numSpotLightMaps-e.numSpotLightShadowsWithMaps;return t.replace(/NUM_DIR_LIGHTS/g,e.numDirLights).replace(/NUM_SPOT_LIGHTS/g,e.numSpotLights).replace(/NUM_SPOT_LIGHT_MAPS/g,e.numSpotLightMaps).replace(/NUM_SPOT_LIGHT_COORDS/g,n).replace(/NUM_RECT_AREA_LIGHTS/g,e.numRectAreaLights).replace(/NUM_POINT_LIGHTS/g,e.numPointLights).replace(/NUM_HEMI_LIGHTS/g,e.numHemiLights).replace(/NUM_DIR_LIGHT_SHADOWS/g,e.numDirLightShadows).replace(/NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS/g,e.numSpotLightShadowsWithMaps).replace(/NUM_SPOT_LIGHT_SHADOWS/g,e.numSpotLightShadows).replace(/NUM_POINT_LIGHT_SHADOWS/g,e.numPointLightShadows)}function b_(t,e){return t.replace(/NUM_CLIPPING_PLANES/g,e.numClippingPlanes).replace(/UNION_CLIPPING_PLANES/g,e.numClippingPlanes-e.numClipIntersection)}const uD=/^[ \t]*#include +<([\w\d./]+)>/gm;function Ih(t){return t.replace(uD,dD)}const fD=new Map([["encodings_fragment","colorspace_fragment"],["encodings_pars_fragment","colorspace_pars_fragment"],["output_fragment","opaque_fragment"]]);function dD(t,e){let n=Ge[e];if(n===void 0){const i=fD.get(e);if(i!==void 0)n=Ge[i],console.warn('THREE.WebGLRenderer: Shader chunk "%s" has been deprecated. Use "%s" instead.',e,i);else throw new Error("Can not resolve #include <"+e+">")}return Ih(n)}const hD=/#pragma unroll_loop_start\s+for\s*\(\s*int\s+i\s*=\s*(\d+)\s*;\s*i\s*<\s*(\d+)\s*;\s*i\s*\+\+\s*\)\s*{([\s\S]+?)}\s+#pragma unroll_loop_end/g;function C_(t){return t.replace(hD,pD)}function pD(t,e,n,i){let r="";for(let s=parseInt(e);s<parseInt(n);s++)r+=i.replace(/\[\s*i\s*\]/g,"[ "+s+" ]").replace(/UNROLLED_LOOP_INDEX/g,s);return r}function R_(t){let e="precision "+t.precision+` float;
precision `+t.precision+" int;";return t.precision==="highp"?e+=`
#define HIGH_PRECISION`:t.precision==="mediump"?e+=`
#define MEDIUM_PRECISION`:t.precision==="lowp"&&(e+=`
#define LOW_PRECISION`),e}function mD(t){let e="SHADOWMAP_TYPE_BASIC";return t.shadowMapType===XS?e="SHADOWMAP_TYPE_PCF":t.shadowMapType===VC?e="SHADOWMAP_TYPE_PCF_SOFT":t.shadowMapType===Ei&&(e="SHADOWMAP_TYPE_VSM"),e}function gD(t){let e="ENVMAP_TYPE_CUBE";if(t.envMap)switch(t.envMapMode){case Do:case Io:e="ENVMAP_TYPE_CUBE";break;case Bu:e="ENVMAP_TYPE_CUBE_UV";break}return e}function vD(t){let e="ENVMAP_MODE_REFLECTION";if(t.envMap)switch(t.envMapMode){case Io:e="ENVMAP_MODE_REFRACTION";break}return e}function _D(t){let e="ENVMAP_BLENDING_NONE";if(t.envMap)switch(t.combine){case $S:e="ENVMAP_BLENDING_MULTIPLY";break;case hR:e="ENVMAP_BLENDING_MIX";break;case pR:e="ENVMAP_BLENDING_ADD";break}return e}function xD(t){const e=t.envMapCubeUVHeight;if(e===null)return null;const n=Math.log2(e)-2,i=1/e;return{texelWidth:1/(3*Math.max(Math.pow(2,n),7*16)),texelHeight:i,maxMip:n}}function yD(t,e,n,i){const r=t.getContext(),s=n.defines;let o=n.vertexShader,a=n.fragmentShader;const l=mD(n),c=gD(n),f=vD(n),h=_D(n),u=xD(n),p=n.isWebGL2?"":oD(n),v=aD(n),g=lD(s),m=r.createProgram();let d,x,_=n.glslVersion?"#version "+n.glslVersion+`
`:"";n.isRawShaderMaterial?(d=["#define SHADER_TYPE "+n.shaderType,"#define SHADER_NAME "+n.shaderName,g].filter(co).join(`
`),d.length>0&&(d+=`
`),x=[p,"#define SHADER_TYPE "+n.shaderType,"#define SHADER_NAME "+n.shaderName,g].filter(co).join(`
`),x.length>0&&(x+=`
`)):(d=[R_(n),"#define SHADER_TYPE "+n.shaderType,"#define SHADER_NAME "+n.shaderName,g,n.extensionClipCullDistance?"#define USE_CLIP_DISTANCE":"",n.batching?"#define USE_BATCHING":"",n.instancing?"#define USE_INSTANCING":"",n.instancingColor?"#define USE_INSTANCING_COLOR":"",n.useFog&&n.fog?"#define USE_FOG":"",n.useFog&&n.fogExp2?"#define FOG_EXP2":"",n.map?"#define USE_MAP":"",n.envMap?"#define USE_ENVMAP":"",n.envMap?"#define "+f:"",n.lightMap?"#define USE_LIGHTMAP":"",n.aoMap?"#define USE_AOMAP":"",n.bumpMap?"#define USE_BUMPMAP":"",n.normalMap?"#define USE_NORMALMAP":"",n.normalMapObjectSpace?"#define USE_NORMALMAP_OBJECTSPACE":"",n.normalMapTangentSpace?"#define USE_NORMALMAP_TANGENTSPACE":"",n.displacementMap?"#define USE_DISPLACEMENTMAP":"",n.emissiveMap?"#define USE_EMISSIVEMAP":"",n.anisotropy?"#define USE_ANISOTROPY":"",n.anisotropyMap?"#define USE_ANISOTROPYMAP":"",n.clearcoatMap?"#define USE_CLEARCOATMAP":"",n.clearcoatRoughnessMap?"#define USE_CLEARCOAT_ROUGHNESSMAP":"",n.clearcoatNormalMap?"#define USE_CLEARCOAT_NORMALMAP":"",n.iridescenceMap?"#define USE_IRIDESCENCEMAP":"",n.iridescenceThicknessMap?"#define USE_IRIDESCENCE_THICKNESSMAP":"",n.specularMap?"#define USE_SPECULARMAP":"",n.specularColorMap?"#define USE_SPECULAR_COLORMAP":"",n.specularIntensityMap?"#define USE_SPECULAR_INTENSITYMAP":"",n.roughnessMap?"#define USE_ROUGHNESSMAP":"",n.metalnessMap?"#define USE_METALNESSMAP":"",n.alphaMap?"#define USE_ALPHAMAP":"",n.alphaHash?"#define USE_ALPHAHASH":"",n.transmission?"#define USE_TRANSMISSION":"",n.transmissionMap?"#define USE_TRANSMISSIONMAP":"",n.thicknessMap?"#define USE_THICKNESSMAP":"",n.sheenColorMap?"#define USE_SHEEN_COLORMAP":"",n.sheenRoughnessMap?"#define USE_SHEEN_ROUGHNESSMAP":"",n.mapUv?"#define MAP_UV "+n.mapUv:"",n.alphaMapUv?"#define ALPHAMAP_UV "+n.alphaMapUv:"",n.lightMapUv?"#define LIGHTMAP_UV "+n.lightMapUv:"",n.aoMapUv?"#define AOMAP_UV "+n.aoMapUv:"",n.emissiveMapUv?"#define EMISSIVEMAP_UV "+n.emissiveMapUv:"",n.bumpMapUv?"#define BUMPMAP_UV "+n.bumpMapUv:"",n.normalMapUv?"#define NORMALMAP_UV "+n.normalMapUv:"",n.displacementMapUv?"#define DISPLACEMENTMAP_UV "+n.displacementMapUv:"",n.metalnessMapUv?"#define METALNESSMAP_UV "+n.metalnessMapUv:"",n.roughnessMapUv?"#define ROUGHNESSMAP_UV "+n.roughnessMapUv:"",n.anisotropyMapUv?"#define ANISOTROPYMAP_UV "+n.anisotropyMapUv:"",n.clearcoatMapUv?"#define CLEARCOATMAP_UV "+n.clearcoatMapUv:"",n.clearcoatNormalMapUv?"#define CLEARCOAT_NORMALMAP_UV "+n.clearcoatNormalMapUv:"",n.clearcoatRoughnessMapUv?"#define CLEARCOAT_ROUGHNESSMAP_UV "+n.clearcoatRoughnessMapUv:"",n.iridescenceMapUv?"#define IRIDESCENCEMAP_UV "+n.iridescenceMapUv:"",n.iridescenceThicknessMapUv?"#define IRIDESCENCE_THICKNESSMAP_UV "+n.iridescenceThicknessMapUv:"",n.sheenColorMapUv?"#define SHEEN_COLORMAP_UV "+n.sheenColorMapUv:"",n.sheenRoughnessMapUv?"#define SHEEN_ROUGHNESSMAP_UV "+n.sheenRoughnessMapUv:"",n.specularMapUv?"#define SPECULARMAP_UV "+n.specularMapUv:"",n.specularColorMapUv?"#define SPECULAR_COLORMAP_UV "+n.specularColorMapUv:"",n.specularIntensityMapUv?"#define SPECULAR_INTENSITYMAP_UV "+n.specularIntensityMapUv:"",n.transmissionMapUv?"#define TRANSMISSIONMAP_UV "+n.transmissionMapUv:"",n.thicknessMapUv?"#define THICKNESSMAP_UV "+n.thicknessMapUv:"",n.vertexTangents&&n.flatShading===!1?"#define USE_TANGENT":"",n.vertexColors?"#define USE_COLOR":"",n.vertexAlphas?"#define USE_COLOR_ALPHA":"",n.vertexUv1s?"#define USE_UV1":"",n.vertexUv2s?"#define USE_UV2":"",n.vertexUv3s?"#define USE_UV3":"",n.pointsUvs?"#define USE_POINTS_UV":"",n.flatShading?"#define FLAT_SHADED":"",n.skinning?"#define USE_SKINNING":"",n.morphTargets?"#define USE_MORPHTARGETS":"",n.morphNormals&&n.flatShading===!1?"#define USE_MORPHNORMALS":"",n.morphColors&&n.isWebGL2?"#define USE_MORPHCOLORS":"",n.morphTargetsCount>0&&n.isWebGL2?"#define MORPHTARGETS_TEXTURE":"",n.morphTargetsCount>0&&n.isWebGL2?"#define MORPHTARGETS_TEXTURE_STRIDE "+n.morphTextureStride:"",n.morphTargetsCount>0&&n.isWebGL2?"#define MORPHTARGETS_COUNT "+n.morphTargetsCount:"",n.doubleSided?"#define DOUBLE_SIDED":"",n.flipSided?"#define FLIP_SIDED":"",n.shadowMapEnabled?"#define USE_SHADOWMAP":"",n.shadowMapEnabled?"#define "+l:"",n.sizeAttenuation?"#define USE_SIZEATTENUATION":"",n.numLightProbes>0?"#define USE_LIGHT_PROBES":"",n.useLegacyLights?"#define LEGACY_LIGHTS":"",n.logarithmicDepthBuffer?"#define USE_LOGDEPTHBUF":"",n.logarithmicDepthBuffer&&n.rendererExtensionFragDepth?"#define USE_LOGDEPTHBUF_EXT":"","uniform mat4 modelMatrix;","uniform mat4 modelViewMatrix;","uniform mat4 projectionMatrix;","uniform mat4 viewMatrix;","uniform mat3 normalMatrix;","uniform vec3 cameraPosition;","uniform bool isOrthographic;","#ifdef USE_INSTANCING","	attribute mat4 instanceMatrix;","#endif","#ifdef USE_INSTANCING_COLOR","	attribute vec3 instanceColor;","#endif","attribute vec3 position;","attribute vec3 normal;","attribute vec2 uv;","#ifdef USE_UV1","	attribute vec2 uv1;","#endif","#ifdef USE_UV2","	attribute vec2 uv2;","#endif","#ifdef USE_UV3","	attribute vec2 uv3;","#endif","#ifdef USE_TANGENT","	attribute vec4 tangent;","#endif","#if defined( USE_COLOR_ALPHA )","	attribute vec4 color;","#elif defined( USE_COLOR )","	attribute vec3 color;","#endif","#if ( defined( USE_MORPHTARGETS ) && ! defined( MORPHTARGETS_TEXTURE ) )","	attribute vec3 morphTarget0;","	attribute vec3 morphTarget1;","	attribute vec3 morphTarget2;","	attribute vec3 morphTarget3;","	#ifdef USE_MORPHNORMALS","		attribute vec3 morphNormal0;","		attribute vec3 morphNormal1;","		attribute vec3 morphNormal2;","		attribute vec3 morphNormal3;","	#else","		attribute vec3 morphTarget4;","		attribute vec3 morphTarget5;","		attribute vec3 morphTarget6;","		attribute vec3 morphTarget7;","	#endif","#endif","#ifdef USE_SKINNING","	attribute vec4 skinIndex;","	attribute vec4 skinWeight;","#endif",`
`].filter(co).join(`
`),x=[p,R_(n),"#define SHADER_TYPE "+n.shaderType,"#define SHADER_NAME "+n.shaderName,g,n.useFog&&n.fog?"#define USE_FOG":"",n.useFog&&n.fogExp2?"#define FOG_EXP2":"",n.map?"#define USE_MAP":"",n.matcap?"#define USE_MATCAP":"",n.envMap?"#define USE_ENVMAP":"",n.envMap?"#define "+c:"",n.envMap?"#define "+f:"",n.envMap?"#define "+h:"",u?"#define CUBEUV_TEXEL_WIDTH "+u.texelWidth:"",u?"#define CUBEUV_TEXEL_HEIGHT "+u.texelHeight:"",u?"#define CUBEUV_MAX_MIP "+u.maxMip+".0":"",n.lightMap?"#define USE_LIGHTMAP":"",n.aoMap?"#define USE_AOMAP":"",n.bumpMap?"#define USE_BUMPMAP":"",n.normalMap?"#define USE_NORMALMAP":"",n.normalMapObjectSpace?"#define USE_NORMALMAP_OBJECTSPACE":"",n.normalMapTangentSpace?"#define USE_NORMALMAP_TANGENTSPACE":"",n.emissiveMap?"#define USE_EMISSIVEMAP":"",n.anisotropy?"#define USE_ANISOTROPY":"",n.anisotropyMap?"#define USE_ANISOTROPYMAP":"",n.clearcoat?"#define USE_CLEARCOAT":"",n.clearcoatMap?"#define USE_CLEARCOATMAP":"",n.clearcoatRoughnessMap?"#define USE_CLEARCOAT_ROUGHNESSMAP":"",n.clearcoatNormalMap?"#define USE_CLEARCOAT_NORMALMAP":"",n.iridescence?"#define USE_IRIDESCENCE":"",n.iridescenceMap?"#define USE_IRIDESCENCEMAP":"",n.iridescenceThicknessMap?"#define USE_IRIDESCENCE_THICKNESSMAP":"",n.specularMap?"#define USE_SPECULARMAP":"",n.specularColorMap?"#define USE_SPECULAR_COLORMAP":"",n.specularIntensityMap?"#define USE_SPECULAR_INTENSITYMAP":"",n.roughnessMap?"#define USE_ROUGHNESSMAP":"",n.metalnessMap?"#define USE_METALNESSMAP":"",n.alphaMap?"#define USE_ALPHAMAP":"",n.alphaTest?"#define USE_ALPHATEST":"",n.alphaHash?"#define USE_ALPHAHASH":"",n.sheen?"#define USE_SHEEN":"",n.sheenColorMap?"#define USE_SHEEN_COLORMAP":"",n.sheenRoughnessMap?"#define USE_SHEEN_ROUGHNESSMAP":"",n.transmission?"#define USE_TRANSMISSION":"",n.transmissionMap?"#define USE_TRANSMISSIONMAP":"",n.thicknessMap?"#define USE_THICKNESSMAP":"",n.vertexTangents&&n.flatShading===!1?"#define USE_TANGENT":"",n.vertexColors||n.instancingColor?"#define USE_COLOR":"",n.vertexAlphas?"#define USE_COLOR_ALPHA":"",n.vertexUv1s?"#define USE_UV1":"",n.vertexUv2s?"#define USE_UV2":"",n.vertexUv3s?"#define USE_UV3":"",n.pointsUvs?"#define USE_POINTS_UV":"",n.gradientMap?"#define USE_GRADIENTMAP":"",n.flatShading?"#define FLAT_SHADED":"",n.doubleSided?"#define DOUBLE_SIDED":"",n.flipSided?"#define FLIP_SIDED":"",n.shadowMapEnabled?"#define USE_SHADOWMAP":"",n.shadowMapEnabled?"#define "+l:"",n.premultipliedAlpha?"#define PREMULTIPLIED_ALPHA":"",n.numLightProbes>0?"#define USE_LIGHT_PROBES":"",n.useLegacyLights?"#define LEGACY_LIGHTS":"",n.decodeVideoTexture?"#define DECODE_VIDEO_TEXTURE":"",n.logarithmicDepthBuffer?"#define USE_LOGDEPTHBUF":"",n.logarithmicDepthBuffer&&n.rendererExtensionFragDepth?"#define USE_LOGDEPTHBUF_EXT":"","uniform mat4 viewMatrix;","uniform vec3 cameraPosition;","uniform bool isOrthographic;",n.toneMapping!==Sr?"#define TONE_MAPPING":"",n.toneMapping!==Sr?Ge.tonemapping_pars_fragment:"",n.toneMapping!==Sr?sD("toneMapping",n.toneMapping):"",n.dithering?"#define DITHERING":"",n.opaque?"#define OPAQUE":"",Ge.colorspace_pars_fragment,rD("linearToOutputTexel",n.outputColorSpace),n.useDepthPacking?"#define DEPTH_PACKING "+n.depthPacking:"",`
`].filter(co).join(`
`)),o=Ih(o),o=A_(o,n),o=b_(o,n),a=Ih(a),a=A_(a,n),a=b_(a,n),o=C_(o),a=C_(a),n.isWebGL2&&n.isRawShaderMaterial!==!0&&(_=`#version 300 es
`,d=[v,"precision mediump sampler2DArray;","#define attribute in","#define varying out","#define texture2D texture"].join(`
`)+`
`+d,x=["precision mediump sampler2DArray;","#define varying in",n.glslVersion===$v?"":"layout(location = 0) out highp vec4 pc_fragColor;",n.glslVersion===$v?"":"#define gl_FragColor pc_fragColor","#define gl_FragDepthEXT gl_FragDepth","#define texture2D texture","#define textureCube texture","#define texture2DProj textureProj","#define texture2DLodEXT textureLod","#define texture2DProjLodEXT textureProjLod","#define textureCubeLodEXT textureLod","#define texture2DGradEXT textureGrad","#define texture2DProjGradEXT textureProjGrad","#define textureCubeGradEXT textureGrad"].join(`
`)+`
`+x);const S=_+d+o,A=_+x+a,E=w_(r,r.VERTEX_SHADER,S),y=w_(r,r.FRAGMENT_SHADER,A);r.attachShader(m,E),r.attachShader(m,y),n.index0AttributeName!==void 0?r.bindAttribLocation(m,0,n.index0AttributeName):n.morphTargets===!0&&r.bindAttribLocation(m,0,"position"),r.linkProgram(m);function D(F){if(t.debug.checkShaderErrors){const Q=r.getProgramInfoLog(m).trim(),L=r.getShaderInfoLog(E).trim(),k=r.getShaderInfoLog(y).trim();let V=!0,Z=!0;if(r.getProgramParameter(m,r.LINK_STATUS)===!1)if(V=!1,typeof t.debug.onShaderError=="function")t.debug.onShaderError(r,m,E,y);else{const N=T_(r,E,"vertex"),z=T_(r,y,"fragment");console.error("THREE.WebGLProgram: Shader Error "+r.getError()+" - VALIDATE_STATUS "+r.getProgramParameter(m,r.VALIDATE_STATUS)+`

Program Info Log: `+Q+`
`+N+`
`+z)}else Q!==""?console.warn("THREE.WebGLProgram: Program Info Log:",Q):(L===""||k==="")&&(Z=!1);Z&&(F.diagnostics={runnable:V,programLog:Q,vertexShader:{log:L,prefix:d},fragmentShader:{log:k,prefix:x}})}r.deleteShader(E),r.deleteShader(y),M=new wc(r,m),T=cD(r,m)}let M;this.getUniforms=function(){return M===void 0&&D(this),M};let T;this.getAttributes=function(){return T===void 0&&D(this),T};let H=n.rendererExtensionParallelShaderCompile===!1;return this.isReady=function(){return H===!1&&(H=r.getProgramParameter(m,eD)),H},this.destroy=function(){i.releaseStatesOfProgram(this),r.deleteProgram(m),this.program=void 0},this.type=n.shaderType,this.name=n.shaderName,this.id=tD++,this.cacheKey=e,this.usedTimes=1,this.program=m,this.vertexShader=E,this.fragmentShader=y,this}let SD=0;class ED{constructor(){this.shaderCache=new Map,this.materialCache=new Map}update(e){const n=e.vertexShader,i=e.fragmentShader,r=this._getShaderStage(n),s=this._getShaderStage(i),o=this._getShaderCacheForMaterial(e);return o.has(r)===!1&&(o.add(r),r.usedTimes++),o.has(s)===!1&&(o.add(s),s.usedTimes++),this}remove(e){const n=this.materialCache.get(e);for(const i of n)i.usedTimes--,i.usedTimes===0&&this.shaderCache.delete(i.code);return this.materialCache.delete(e),this}getVertexShaderID(e){return this._getShaderStage(e.vertexShader).id}getFragmentShaderID(e){return this._getShaderStage(e.fragmentShader).id}dispose(){this.shaderCache.clear(),this.materialCache.clear()}_getShaderCacheForMaterial(e){const n=this.materialCache;let i=n.get(e);return i===void 0&&(i=new Set,n.set(e,i)),i}_getShaderStage(e){const n=this.shaderCache;let i=n.get(e);return i===void 0&&(i=new MD(e),n.set(e,i)),i}}class MD{constructor(e){this.id=SD++,this.code=e,this.usedTimes=0}}function wD(t,e,n,i,r,s,o){const a=new cE,l=new ED,c=[],f=r.isWebGL2,h=r.logarithmicDepthBuffer,u=r.vertexTextures;let p=r.precision;const v={MeshDepthMaterial:"depth",MeshDistanceMaterial:"distanceRGBA",MeshNormalMaterial:"normal",MeshBasicMaterial:"basic",MeshLambertMaterial:"lambert",MeshPhongMaterial:"phong",MeshToonMaterial:"toon",MeshStandardMaterial:"physical",MeshPhysicalMaterial:"physical",MeshMatcapMaterial:"matcap",LineBasicMaterial:"basic",LineDashedMaterial:"dashed",PointsMaterial:"points",ShadowMaterial:"shadow",SpriteMaterial:"sprite"};function g(M){return M===0?"uv":`uv${M}`}function m(M,T,H,F,Q){const L=F.fog,k=Q.geometry,V=M.isMeshStandardMaterial?F.environment:null,Z=(M.isMeshStandardMaterial?n:e).get(M.envMap||V),N=Z&&Z.mapping===Bu?Z.image.height:null,z=v[M.type];M.precision!==null&&(p=r.getMaxPrecision(M.precision),p!==M.precision&&console.warn("THREE.WebGLProgram.getParameters:",M.precision,"not supported, using",p,"instead."));const W=k.morphAttributes.position||k.morphAttributes.normal||k.morphAttributes.color,ee=W!==void 0?W.length:0;let ne=0;k.morphAttributes.position!==void 0&&(ne=1),k.morphAttributes.normal!==void 0&&(ne=2),k.morphAttributes.color!==void 0&&(ne=3);let O,X,J,ie;if(z){const Xt=si[z];O=Xt.vertexShader,X=Xt.fragmentShader}else O=M.vertexShader,X=M.fragmentShader,l.update(M),J=l.getVertexShaderID(M),ie=l.getFragmentShaderID(M);const te=t.getRenderTarget(),pe=Q.isInstancedMesh===!0,xe=Q.isBatchedMesh===!0,_e=!!M.map,Ie=!!M.matcap,j=!!Z,Oe=!!M.aoMap,Ee=!!M.lightMap,Le=!!M.bumpMap,we=!!M.normalMap,it=!!M.displacementMap,Ae=!!M.emissiveMap,R=!!M.metalnessMap,w=!!M.roughnessMap,$=M.anisotropy>0,ae=M.clearcoat>0,se=M.iridescence>0,le=M.sheen>0,be=M.transmission>0,ve=$&&!!M.anisotropyMap,Me=ae&&!!M.clearcoatMap,De=ae&&!!M.clearcoatNormalMap,Be=ae&&!!M.clearcoatRoughnessMap,oe=se&&!!M.iridescenceMap,Ze=se&&!!M.iridescenceThicknessMap,P=le&&!!M.sheenColorMap,re=le&&!!M.sheenRoughnessMap,me=!!M.specularMap,ue=!!M.specularColorMap,Ce=!!M.specularIntensityMap,Xe=be&&!!M.transmissionMap,Qe=be&&!!M.thicknessMap,We=!!M.gradientMap,he=!!M.alphaMap,U=M.alphaTest>0,fe=!!M.alphaHash,de=!!M.extensions,Ne=!!k.attributes.uv1,Re=!!k.attributes.uv2,et=!!k.attributes.uv3;let tt=Sr;return M.toneMapped&&(te===null||te.isXRRenderTarget===!0)&&(tt=t.toneMapping),{isWebGL2:f,shaderID:z,shaderType:M.type,shaderName:M.name,vertexShader:O,fragmentShader:X,defines:M.defines,customVertexShaderID:J,customFragmentShaderID:ie,isRawShaderMaterial:M.isRawShaderMaterial===!0,glslVersion:M.glslVersion,precision:p,batching:xe,instancing:pe,instancingColor:pe&&Q.instanceColor!==null,supportsVertexTextures:u,outputColorSpace:te===null?t.outputColorSpace:te.isXRRenderTarget===!0?te.texture.colorSpace:Bi,map:_e,matcap:Ie,envMap:j,envMapMode:j&&Z.mapping,envMapCubeUVHeight:N,aoMap:Oe,lightMap:Ee,bumpMap:Le,normalMap:we,displacementMap:u&&it,emissiveMap:Ae,normalMapObjectSpace:we&&M.normalMapType===NR,normalMapTangentSpace:we&&M.normalMapType===iE,metalnessMap:R,roughnessMap:w,anisotropy:$,anisotropyMap:ve,clearcoat:ae,clearcoatMap:Me,clearcoatNormalMap:De,clearcoatRoughnessMap:Be,iridescence:se,iridescenceMap:oe,iridescenceThicknessMap:Ze,sheen:le,sheenColorMap:P,sheenRoughnessMap:re,specularMap:me,specularColorMap:ue,specularIntensityMap:Ce,transmission:be,transmissionMap:Xe,thicknessMap:Qe,gradientMap:We,opaque:M.transparent===!1&&M.blending===So,alphaMap:he,alphaTest:U,alphaHash:fe,combine:M.combine,mapUv:_e&&g(M.map.channel),aoMapUv:Oe&&g(M.aoMap.channel),lightMapUv:Ee&&g(M.lightMap.channel),bumpMapUv:Le&&g(M.bumpMap.channel),normalMapUv:we&&g(M.normalMap.channel),displacementMapUv:it&&g(M.displacementMap.channel),emissiveMapUv:Ae&&g(M.emissiveMap.channel),metalnessMapUv:R&&g(M.metalnessMap.channel),roughnessMapUv:w&&g(M.roughnessMap.channel),anisotropyMapUv:ve&&g(M.anisotropyMap.channel),clearcoatMapUv:Me&&g(M.clearcoatMap.channel),clearcoatNormalMapUv:De&&g(M.clearcoatNormalMap.channel),clearcoatRoughnessMapUv:Be&&g(M.clearcoatRoughnessMap.channel),iridescenceMapUv:oe&&g(M.iridescenceMap.channel),iridescenceThicknessMapUv:Ze&&g(M.iridescenceThicknessMap.channel),sheenColorMapUv:P&&g(M.sheenColorMap.channel),sheenRoughnessMapUv:re&&g(M.sheenRoughnessMap.channel),specularMapUv:me&&g(M.specularMap.channel),specularColorMapUv:ue&&g(M.specularColorMap.channel),specularIntensityMapUv:Ce&&g(M.specularIntensityMap.channel),transmissionMapUv:Xe&&g(M.transmissionMap.channel),thicknessMapUv:Qe&&g(M.thicknessMap.channel),alphaMapUv:he&&g(M.alphaMap.channel),vertexTangents:!!k.attributes.tangent&&(we||$),vertexColors:M.vertexColors,vertexAlphas:M.vertexColors===!0&&!!k.attributes.color&&k.attributes.color.itemSize===4,vertexUv1s:Ne,vertexUv2s:Re,vertexUv3s:et,pointsUvs:Q.isPoints===!0&&!!k.attributes.uv&&(_e||he),fog:!!L,useFog:M.fog===!0,fogExp2:L&&L.isFogExp2,flatShading:M.flatShading===!0,sizeAttenuation:M.sizeAttenuation===!0,logarithmicDepthBuffer:h,skinning:Q.isSkinnedMesh===!0,morphTargets:k.morphAttributes.position!==void 0,morphNormals:k.morphAttributes.normal!==void 0,morphColors:k.morphAttributes.color!==void 0,morphTargetsCount:ee,morphTextureStride:ne,numDirLights:T.directional.length,numPointLights:T.point.length,numSpotLights:T.spot.length,numSpotLightMaps:T.spotLightMap.length,numRectAreaLights:T.rectArea.length,numHemiLights:T.hemi.length,numDirLightShadows:T.directionalShadowMap.length,numPointLightShadows:T.pointShadowMap.length,numSpotLightShadows:T.spotShadowMap.length,numSpotLightShadowsWithMaps:T.numSpotLightShadowsWithMaps,numLightProbes:T.numLightProbes,numClippingPlanes:o.numPlanes,numClipIntersection:o.numIntersection,dithering:M.dithering,shadowMapEnabled:t.shadowMap.enabled&&H.length>0,shadowMapType:t.shadowMap.type,toneMapping:tt,useLegacyLights:t._useLegacyLights,decodeVideoTexture:_e&&M.map.isVideoTexture===!0&&st.getTransfer(M.map.colorSpace)===ct,premultipliedAlpha:M.premultipliedAlpha,doubleSided:M.side===Ai,flipSided:M.side===hn,useDepthPacking:M.depthPacking>=0,depthPacking:M.depthPacking||0,index0AttributeName:M.index0AttributeName,extensionDerivatives:de&&M.extensions.derivatives===!0,extensionFragDepth:de&&M.extensions.fragDepth===!0,extensionDrawBuffers:de&&M.extensions.drawBuffers===!0,extensionShaderTextureLOD:de&&M.extensions.shaderTextureLOD===!0,extensionClipCullDistance:de&&M.extensions.clipCullDistance&&i.has("WEBGL_clip_cull_distance"),rendererExtensionFragDepth:f||i.has("EXT_frag_depth"),rendererExtensionDrawBuffers:f||i.has("WEBGL_draw_buffers"),rendererExtensionShaderTextureLod:f||i.has("EXT_shader_texture_lod"),rendererExtensionParallelShaderCompile:i.has("KHR_parallel_shader_compile"),customProgramCacheKey:M.customProgramCacheKey()}}function d(M){const T=[];if(M.shaderID?T.push(M.shaderID):(T.push(M.customVertexShaderID),T.push(M.customFragmentShaderID)),M.defines!==void 0)for(const H in M.defines)T.push(H),T.push(M.defines[H]);return M.isRawShaderMaterial===!1&&(x(T,M),_(T,M),T.push(t.outputColorSpace)),T.push(M.customProgramCacheKey),T.join()}function x(M,T){M.push(T.precision),M.push(T.outputColorSpace),M.push(T.envMapMode),M.push(T.envMapCubeUVHeight),M.push(T.mapUv),M.push(T.alphaMapUv),M.push(T.lightMapUv),M.push(T.aoMapUv),M.push(T.bumpMapUv),M.push(T.normalMapUv),M.push(T.displacementMapUv),M.push(T.emissiveMapUv),M.push(T.metalnessMapUv),M.push(T.roughnessMapUv),M.push(T.anisotropyMapUv),M.push(T.clearcoatMapUv),M.push(T.clearcoatNormalMapUv),M.push(T.clearcoatRoughnessMapUv),M.push(T.iridescenceMapUv),M.push(T.iridescenceThicknessMapUv),M.push(T.sheenColorMapUv),M.push(T.sheenRoughnessMapUv),M.push(T.specularMapUv),M.push(T.specularColorMapUv),M.push(T.specularIntensityMapUv),M.push(T.transmissionMapUv),M.push(T.thicknessMapUv),M.push(T.combine),M.push(T.fogExp2),M.push(T.sizeAttenuation),M.push(T.morphTargetsCount),M.push(T.morphAttributeCount),M.push(T.numDirLights),M.push(T.numPointLights),M.push(T.numSpotLights),M.push(T.numSpotLightMaps),M.push(T.numHemiLights),M.push(T.numRectAreaLights),M.push(T.numDirLightShadows),M.push(T.numPointLightShadows),M.push(T.numSpotLightShadows),M.push(T.numSpotLightShadowsWithMaps),M.push(T.numLightProbes),M.push(T.shadowMapType),M.push(T.toneMapping),M.push(T.numClippingPlanes),M.push(T.numClipIntersection),M.push(T.depthPacking)}function _(M,T){a.disableAll(),T.isWebGL2&&a.enable(0),T.supportsVertexTextures&&a.enable(1),T.instancing&&a.enable(2),T.instancingColor&&a.enable(3),T.matcap&&a.enable(4),T.envMap&&a.enable(5),T.normalMapObjectSpace&&a.enable(6),T.normalMapTangentSpace&&a.enable(7),T.clearcoat&&a.enable(8),T.iridescence&&a.enable(9),T.alphaTest&&a.enable(10),T.vertexColors&&a.enable(11),T.vertexAlphas&&a.enable(12),T.vertexUv1s&&a.enable(13),T.vertexUv2s&&a.enable(14),T.vertexUv3s&&a.enable(15),T.vertexTangents&&a.enable(16),T.anisotropy&&a.enable(17),T.alphaHash&&a.enable(18),T.batching&&a.enable(19),M.push(a.mask),a.disableAll(),T.fog&&a.enable(0),T.useFog&&a.enable(1),T.flatShading&&a.enable(2),T.logarithmicDepthBuffer&&a.enable(3),T.skinning&&a.enable(4),T.morphTargets&&a.enable(5),T.morphNormals&&a.enable(6),T.morphColors&&a.enable(7),T.premultipliedAlpha&&a.enable(8),T.shadowMapEnabled&&a.enable(9),T.useLegacyLights&&a.enable(10),T.doubleSided&&a.enable(11),T.flipSided&&a.enable(12),T.useDepthPacking&&a.enable(13),T.dithering&&a.enable(14),T.transmission&&a.enable(15),T.sheen&&a.enable(16),T.opaque&&a.enable(17),T.pointsUvs&&a.enable(18),T.decodeVideoTexture&&a.enable(19),M.push(a.mask)}function S(M){const T=v[M.type];let H;if(T){const F=si[T];H=oP.clone(F.uniforms)}else H=M.uniforms;return H}function A(M,T){let H;for(let F=0,Q=c.length;F<Q;F++){const L=c[F];if(L.cacheKey===T){H=L,++H.usedTimes;break}}return H===void 0&&(H=new yD(t,T,M,s),c.push(H)),H}function E(M){if(--M.usedTimes===0){const T=c.indexOf(M);c[T]=c[c.length-1],c.pop(),M.destroy()}}function y(M){l.remove(M)}function D(){l.dispose()}return{getParameters:m,getProgramCacheKey:d,getUniforms:S,acquireProgram:A,releaseProgram:E,releaseShaderCache:y,programs:c,dispose:D}}function TD(){let t=new WeakMap;function e(s){let o=t.get(s);return o===void 0&&(o={},t.set(s,o)),o}function n(s){t.delete(s)}function i(s,o,a){t.get(s)[o]=a}function r(){t=new WeakMap}return{get:e,remove:n,update:i,dispose:r}}function AD(t,e){return t.groupOrder!==e.groupOrder?t.groupOrder-e.groupOrder:t.renderOrder!==e.renderOrder?t.renderOrder-e.renderOrder:t.material.id!==e.material.id?t.material.id-e.material.id:t.z!==e.z?t.z-e.z:t.id-e.id}function P_(t,e){return t.groupOrder!==e.groupOrder?t.groupOrder-e.groupOrder:t.renderOrder!==e.renderOrder?t.renderOrder-e.renderOrder:t.z!==e.z?e.z-t.z:t.id-e.id}function L_(){const t=[];let e=0;const n=[],i=[],r=[];function s(){e=0,n.length=0,i.length=0,r.length=0}function o(h,u,p,v,g,m){let d=t[e];return d===void 0?(d={id:h.id,object:h,geometry:u,material:p,groupOrder:v,renderOrder:h.renderOrder,z:g,group:m},t[e]=d):(d.id=h.id,d.object=h,d.geometry=u,d.material=p,d.groupOrder=v,d.renderOrder=h.renderOrder,d.z=g,d.group=m),e++,d}function a(h,u,p,v,g,m){const d=o(h,u,p,v,g,m);p.transmission>0?i.push(d):p.transparent===!0?r.push(d):n.push(d)}function l(h,u,p,v,g,m){const d=o(h,u,p,v,g,m);p.transmission>0?i.unshift(d):p.transparent===!0?r.unshift(d):n.unshift(d)}function c(h,u){n.length>1&&n.sort(h||AD),i.length>1&&i.sort(u||P_),r.length>1&&r.sort(u||P_)}function f(){for(let h=e,u=t.length;h<u;h++){const p=t[h];if(p.id===null)break;p.id=null,p.object=null,p.geometry=null,p.material=null,p.group=null}}return{opaque:n,transmissive:i,transparent:r,init:s,push:a,unshift:l,finish:f,sort:c}}function bD(){let t=new WeakMap;function e(i,r){const s=t.get(i);let o;return s===void 0?(o=new L_,t.set(i,[o])):r>=s.length?(o=new L_,s.push(o)):o=s[r],o}function n(){t=new WeakMap}return{get:e,dispose:n}}function CD(){const t={};return{get:function(e){if(t[e.id]!==void 0)return t[e.id];let n;switch(e.type){case"DirectionalLight":n={direction:new B,color:new Ke};break;case"SpotLight":n={position:new B,direction:new B,color:new Ke,distance:0,coneCos:0,penumbraCos:0,decay:0};break;case"PointLight":n={position:new B,color:new Ke,distance:0,decay:0};break;case"HemisphereLight":n={direction:new B,skyColor:new Ke,groundColor:new Ke};break;case"RectAreaLight":n={color:new Ke,position:new B,halfWidth:new B,halfHeight:new B};break}return t[e.id]=n,n}}}function RD(){const t={};return{get:function(e){if(t[e.id]!==void 0)return t[e.id];let n;switch(e.type){case"DirectionalLight":n={shadowBias:0,shadowNormalBias:0,shadowRadius:1,shadowMapSize:new ze};break;case"SpotLight":n={shadowBias:0,shadowNormalBias:0,shadowRadius:1,shadowMapSize:new ze};break;case"PointLight":n={shadowBias:0,shadowNormalBias:0,shadowRadius:1,shadowMapSize:new ze,shadowCameraNear:1,shadowCameraFar:1e3};break}return t[e.id]=n,n}}}let PD=0;function LD(t,e){return(e.castShadow?2:0)-(t.castShadow?2:0)+(e.map?1:0)-(t.map?1:0)}function ND(t,e){const n=new CD,i=RD(),r={version:0,hash:{directionalLength:-1,pointLength:-1,spotLength:-1,rectAreaLength:-1,hemiLength:-1,numDirectionalShadows:-1,numPointShadows:-1,numSpotShadows:-1,numSpotMaps:-1,numLightProbes:-1},ambient:[0,0,0],probe:[],directional:[],directionalShadow:[],directionalShadowMap:[],directionalShadowMatrix:[],spot:[],spotLightMap:[],spotShadow:[],spotShadowMap:[],spotLightMatrix:[],rectArea:[],rectAreaLTC1:null,rectAreaLTC2:null,point:[],pointShadow:[],pointShadowMap:[],pointShadowMatrix:[],hemi:[],numSpotLightShadowsWithMaps:0,numLightProbes:0};for(let f=0;f<9;f++)r.probe.push(new B);const s=new B,o=new Mt,a=new Mt;function l(f,h){let u=0,p=0,v=0;for(let F=0;F<9;F++)r.probe[F].set(0,0,0);let g=0,m=0,d=0,x=0,_=0,S=0,A=0,E=0,y=0,D=0,M=0;f.sort(LD);const T=h===!0?Math.PI:1;for(let F=0,Q=f.length;F<Q;F++){const L=f[F],k=L.color,V=L.intensity,Z=L.distance,N=L.shadow&&L.shadow.map?L.shadow.map.texture:null;if(L.isAmbientLight)u+=k.r*V*T,p+=k.g*V*T,v+=k.b*V*T;else if(L.isLightProbe){for(let z=0;z<9;z++)r.probe[z].addScaledVector(L.sh.coefficients[z],V);M++}else if(L.isDirectionalLight){const z=n.get(L);if(z.color.copy(L.color).multiplyScalar(L.intensity*T),L.castShadow){const W=L.shadow,ee=i.get(L);ee.shadowBias=W.bias,ee.shadowNormalBias=W.normalBias,ee.shadowRadius=W.radius,ee.shadowMapSize=W.mapSize,r.directionalShadow[g]=ee,r.directionalShadowMap[g]=N,r.directionalShadowMatrix[g]=L.shadow.matrix,S++}r.directional[g]=z,g++}else if(L.isSpotLight){const z=n.get(L);z.position.setFromMatrixPosition(L.matrixWorld),z.color.copy(k).multiplyScalar(V*T),z.distance=Z,z.coneCos=Math.cos(L.angle),z.penumbraCos=Math.cos(L.angle*(1-L.penumbra)),z.decay=L.decay,r.spot[d]=z;const W=L.shadow;if(L.map&&(r.spotLightMap[y]=L.map,y++,W.updateMatrices(L),L.castShadow&&D++),r.spotLightMatrix[d]=W.matrix,L.castShadow){const ee=i.get(L);ee.shadowBias=W.bias,ee.shadowNormalBias=W.normalBias,ee.shadowRadius=W.radius,ee.shadowMapSize=W.mapSize,r.spotShadow[d]=ee,r.spotShadowMap[d]=N,E++}d++}else if(L.isRectAreaLight){const z=n.get(L);z.color.copy(k).multiplyScalar(V),z.halfWidth.set(L.width*.5,0,0),z.halfHeight.set(0,L.height*.5,0),r.rectArea[x]=z,x++}else if(L.isPointLight){const z=n.get(L);if(z.color.copy(L.color).multiplyScalar(L.intensity*T),z.distance=L.distance,z.decay=L.decay,L.castShadow){const W=L.shadow,ee=i.get(L);ee.shadowBias=W.bias,ee.shadowNormalBias=W.normalBias,ee.shadowRadius=W.radius,ee.shadowMapSize=W.mapSize,ee.shadowCameraNear=W.camera.near,ee.shadowCameraFar=W.camera.far,r.pointShadow[m]=ee,r.pointShadowMap[m]=N,r.pointShadowMatrix[m]=L.shadow.matrix,A++}r.point[m]=z,m++}else if(L.isHemisphereLight){const z=n.get(L);z.skyColor.copy(L.color).multiplyScalar(V*T),z.groundColor.copy(L.groundColor).multiplyScalar(V*T),r.hemi[_]=z,_++}}x>0&&(e.isWebGL2?t.has("OES_texture_float_linear")===!0?(r.rectAreaLTC1=ge.LTC_FLOAT_1,r.rectAreaLTC2=ge.LTC_FLOAT_2):(r.rectAreaLTC1=ge.LTC_HALF_1,r.rectAreaLTC2=ge.LTC_HALF_2):t.has("OES_texture_float_linear")===!0?(r.rectAreaLTC1=ge.LTC_FLOAT_1,r.rectAreaLTC2=ge.LTC_FLOAT_2):t.has("OES_texture_half_float_linear")===!0?(r.rectAreaLTC1=ge.LTC_HALF_1,r.rectAreaLTC2=ge.LTC_HALF_2):console.error("THREE.WebGLRenderer: Unable to use RectAreaLight. Missing WebGL extensions.")),r.ambient[0]=u,r.ambient[1]=p,r.ambient[2]=v;const H=r.hash;(H.directionalLength!==g||H.pointLength!==m||H.spotLength!==d||H.rectAreaLength!==x||H.hemiLength!==_||H.numDirectionalShadows!==S||H.numPointShadows!==A||H.numSpotShadows!==E||H.numSpotMaps!==y||H.numLightProbes!==M)&&(r.directional.length=g,r.spot.length=d,r.rectArea.length=x,r.point.length=m,r.hemi.length=_,r.directionalShadow.length=S,r.directionalShadowMap.length=S,r.pointShadow.length=A,r.pointShadowMap.length=A,r.spotShadow.length=E,r.spotShadowMap.length=E,r.directionalShadowMatrix.length=S,r.pointShadowMatrix.length=A,r.spotLightMatrix.length=E+y-D,r.spotLightMap.length=y,r.numSpotLightShadowsWithMaps=D,r.numLightProbes=M,H.directionalLength=g,H.pointLength=m,H.spotLength=d,H.rectAreaLength=x,H.hemiLength=_,H.numDirectionalShadows=S,H.numPointShadows=A,H.numSpotShadows=E,H.numSpotMaps=y,H.numLightProbes=M,r.version=PD++)}function c(f,h){let u=0,p=0,v=0,g=0,m=0;const d=h.matrixWorldInverse;for(let x=0,_=f.length;x<_;x++){const S=f[x];if(S.isDirectionalLight){const A=r.directional[u];A.direction.setFromMatrixPosition(S.matrixWorld),s.setFromMatrixPosition(S.target.matrixWorld),A.direction.sub(s),A.direction.transformDirection(d),u++}else if(S.isSpotLight){const A=r.spot[v];A.position.setFromMatrixPosition(S.matrixWorld),A.position.applyMatrix4(d),A.direction.setFromMatrixPosition(S.matrixWorld),s.setFromMatrixPosition(S.target.matrixWorld),A.direction.sub(s),A.direction.transformDirection(d),v++}else if(S.isRectAreaLight){const A=r.rectArea[g];A.position.setFromMatrixPosition(S.matrixWorld),A.position.applyMatrix4(d),a.identity(),o.copy(S.matrixWorld),o.premultiply(d),a.extractRotation(o),A.halfWidth.set(S.width*.5,0,0),A.halfHeight.set(0,S.height*.5,0),A.halfWidth.applyMatrix4(a),A.halfHeight.applyMatrix4(a),g++}else if(S.isPointLight){const A=r.point[p];A.position.setFromMatrixPosition(S.matrixWorld),A.position.applyMatrix4(d),p++}else if(S.isHemisphereLight){const A=r.hemi[m];A.direction.setFromMatrixPosition(S.matrixWorld),A.direction.transformDirection(d),m++}}}return{setup:l,setupView:c,state:r}}function N_(t,e){const n=new ND(t,e),i=[],r=[];function s(){i.length=0,r.length=0}function o(h){i.push(h)}function a(h){r.push(h)}function l(h){n.setup(i,h)}function c(h){n.setupView(i,h)}return{init:s,state:{lightsArray:i,shadowsArray:r,lights:n},setupLights:l,setupLightsView:c,pushLight:o,pushShadow:a}}function DD(t,e){let n=new WeakMap;function i(s,o=0){const a=n.get(s);let l;return a===void 0?(l=new N_(t,e),n.set(s,[l])):o>=a.length?(l=new N_(t,e),a.push(l)):l=a[o],l}function r(){n=new WeakMap}return{get:i,dispose:r}}class ID extends Go{constructor(e){super(),this.isMeshDepthMaterial=!0,this.type="MeshDepthMaterial",this.depthPacking=PR,this.map=null,this.alphaMap=null,this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.wireframe=!1,this.wireframeLinewidth=1,this.setValues(e)}copy(e){return super.copy(e),this.depthPacking=e.depthPacking,this.map=e.map,this.alphaMap=e.alphaMap,this.displacementMap=e.displacementMap,this.displacementScale=e.displacementScale,this.displacementBias=e.displacementBias,this.wireframe=e.wireframe,this.wireframeLinewidth=e.wireframeLinewidth,this}}class UD extends Go{constructor(e){super(),this.isMeshDistanceMaterial=!0,this.type="MeshDistanceMaterial",this.map=null,this.alphaMap=null,this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.setValues(e)}copy(e){return super.copy(e),this.map=e.map,this.alphaMap=e.alphaMap,this.displacementMap=e.displacementMap,this.displacementScale=e.displacementScale,this.displacementBias=e.displacementBias,this}}const OD=`void main() {
	gl_Position = vec4( position, 1.0 );
}`,FD=`uniform sampler2D shadow_pass;
uniform vec2 resolution;
uniform float radius;
#include <packing>
void main() {
	const float samples = float( VSM_SAMPLES );
	float mean = 0.0;
	float squared_mean = 0.0;
	float uvStride = samples <= 1.0 ? 0.0 : 2.0 / ( samples - 1.0 );
	float uvStart = samples <= 1.0 ? 0.0 : - 1.0;
	for ( float i = 0.0; i < samples; i ++ ) {
		float uvOffset = uvStart + i * uvStride;
		#ifdef HORIZONTAL_PASS
			vec2 distribution = unpackRGBATo2Half( texture2D( shadow_pass, ( gl_FragCoord.xy + vec2( uvOffset, 0.0 ) * radius ) / resolution ) );
			mean += distribution.x;
			squared_mean += distribution.y * distribution.y + distribution.x * distribution.x;
		#else
			float depth = unpackRGBAToDepth( texture2D( shadow_pass, ( gl_FragCoord.xy + vec2( 0.0, uvOffset ) * radius ) / resolution ) );
			mean += depth;
			squared_mean += depth * depth;
		#endif
	}
	mean = mean / samples;
	squared_mean = squared_mean / samples;
	float std_dev = sqrt( squared_mean - mean * mean );
	gl_FragColor = pack2HalfToRGBA( vec2( mean, std_dev ) );
}`;function kD(t,e,n){let i=new om;const r=new ze,s=new ze,o=new Dt,a=new ID({depthPacking:LR}),l=new UD,c={},f=n.maxTextureSize,h={[Cr]:hn,[hn]:Cr,[Ai]:Ai},u=new xs({defines:{VSM_SAMPLES:8},uniforms:{shadow_pass:{value:null},resolution:{value:new ze},radius:{value:4}},vertexShader:OD,fragmentShader:FD}),p=u.clone();p.defines.HORIZONTAL_PASS=1;const v=new Jn;v.setAttribute("position",new En(new Float32Array([-1,-1,.5,3,-1,.5,-1,3,.5]),3));const g=new Pi(v,u),m=this;this.enabled=!1,this.autoUpdate=!0,this.needsUpdate=!1,this.type=XS;let d=this.type;this.render=function(E,y,D){if(m.enabled===!1||m.autoUpdate===!1&&m.needsUpdate===!1||E.length===0)return;const M=t.getRenderTarget(),T=t.getActiveCubeFace(),H=t.getActiveMipmapLevel(),F=t.state;F.setBlending(yr),F.buffers.color.setClear(1,1,1,1),F.buffers.depth.setTest(!0),F.setScissorTest(!1);const Q=d!==Ei&&this.type===Ei,L=d===Ei&&this.type!==Ei;for(let k=0,V=E.length;k<V;k++){const Z=E[k],N=Z.shadow;if(N===void 0){console.warn("THREE.WebGLShadowMap:",Z,"has no shadow.");continue}if(N.autoUpdate===!1&&N.needsUpdate===!1)continue;r.copy(N.mapSize);const z=N.getFrameExtents();if(r.multiply(z),s.copy(N.mapSize),(r.x>f||r.y>f)&&(r.x>f&&(s.x=Math.floor(f/z.x),r.x=s.x*z.x,N.mapSize.x=s.x),r.y>f&&(s.y=Math.floor(f/z.y),r.y=s.y*z.y,N.mapSize.y=s.y)),N.map===null||Q===!0||L===!0){const ee=this.type!==Ei?{minFilter:Kt,magFilter:Kt}:{};N.map!==null&&N.map.dispose(),N.map=new _s(r.x,r.y,ee),N.map.texture.name=Z.name+".shadowMap",N.camera.updateProjectionMatrix()}t.setRenderTarget(N.map),t.clear();const W=N.getViewportCount();for(let ee=0;ee<W;ee++){const ne=N.getViewport(ee);o.set(s.x*ne.x,s.y*ne.y,s.x*ne.z,s.y*ne.w),F.viewport(o),N.updateMatrices(Z,ee),i=N.getFrustum(),S(y,D,N.camera,Z,this.type)}N.isPointLightShadow!==!0&&this.type===Ei&&x(N,D),N.needsUpdate=!1}d=this.type,m.needsUpdate=!1,t.setRenderTarget(M,T,H)};function x(E,y){const D=e.update(g);u.defines.VSM_SAMPLES!==E.blurSamples&&(u.defines.VSM_SAMPLES=E.blurSamples,p.defines.VSM_SAMPLES=E.blurSamples,u.needsUpdate=!0,p.needsUpdate=!0),E.mapPass===null&&(E.mapPass=new _s(r.x,r.y)),u.uniforms.shadow_pass.value=E.map.texture,u.uniforms.resolution.value=E.mapSize,u.uniforms.radius.value=E.radius,t.setRenderTarget(E.mapPass),t.clear(),t.renderBufferDirect(y,null,D,u,g,null),p.uniforms.shadow_pass.value=E.mapPass.texture,p.uniforms.resolution.value=E.mapSize,p.uniforms.radius.value=E.radius,t.setRenderTarget(E.map),t.clear(),t.renderBufferDirect(y,null,D,p,g,null)}function _(E,y,D,M){let T=null;const H=D.isPointLight===!0?E.customDistanceMaterial:E.customDepthMaterial;if(H!==void 0)T=H;else if(T=D.isPointLight===!0?l:a,t.localClippingEnabled&&y.clipShadows===!0&&Array.isArray(y.clippingPlanes)&&y.clippingPlanes.length!==0||y.displacementMap&&y.displacementScale!==0||y.alphaMap&&y.alphaTest>0||y.map&&y.alphaTest>0){const F=T.uuid,Q=y.uuid;let L=c[F];L===void 0&&(L={},c[F]=L);let k=L[Q];k===void 0&&(k=T.clone(),L[Q]=k,y.addEventListener("dispose",A)),T=k}if(T.visible=y.visible,T.wireframe=y.wireframe,M===Ei?T.side=y.shadowSide!==null?y.shadowSide:y.side:T.side=y.shadowSide!==null?y.shadowSide:h[y.side],T.alphaMap=y.alphaMap,T.alphaTest=y.alphaTest,T.map=y.map,T.clipShadows=y.clipShadows,T.clippingPlanes=y.clippingPlanes,T.clipIntersection=y.clipIntersection,T.displacementMap=y.displacementMap,T.displacementScale=y.displacementScale,T.displacementBias=y.displacementBias,T.wireframeLinewidth=y.wireframeLinewidth,T.linewidth=y.linewidth,D.isPointLight===!0&&T.isMeshDistanceMaterial===!0){const F=t.properties.get(T);F.light=D}return T}function S(E,y,D,M,T){if(E.visible===!1)return;if(E.layers.test(y.layers)&&(E.isMesh||E.isLine||E.isPoints)&&(E.castShadow||E.receiveShadow&&T===Ei)&&(!E.frustumCulled||i.intersectsObject(E))){E.modelViewMatrix.multiplyMatrices(D.matrixWorldInverse,E.matrixWorld);const Q=e.update(E),L=E.material;if(Array.isArray(L)){const k=Q.groups;for(let V=0,Z=k.length;V<Z;V++){const N=k[V],z=L[N.materialIndex];if(z&&z.visible){const W=_(E,z,M,T);E.onBeforeShadow(t,E,y,D,Q,W,N),t.renderBufferDirect(D,null,Q,W,E,N),E.onAfterShadow(t,E,y,D,Q,W,N)}}}else if(L.visible){const k=_(E,L,M,T);E.onBeforeShadow(t,E,y,D,Q,k,null),t.renderBufferDirect(D,null,Q,k,E,null),E.onAfterShadow(t,E,y,D,Q,k,null)}}const F=E.children;for(let Q=0,L=F.length;Q<L;Q++)S(F[Q],y,D,M,T)}function A(E){E.target.removeEventListener("dispose",A);for(const D in c){const M=c[D],T=E.target.uuid;T in M&&(M[T].dispose(),delete M[T])}}}function zD(t,e,n){const i=n.isWebGL2;function r(){let U=!1;const fe=new Dt;let de=null;const Ne=new Dt(0,0,0,0);return{setMask:function(Re){de!==Re&&!U&&(t.colorMask(Re,Re,Re,Re),de=Re)},setLocked:function(Re){U=Re},setClear:function(Re,et,tt,Ct,Xt){Xt===!0&&(Re*=Ct,et*=Ct,tt*=Ct),fe.set(Re,et,tt,Ct),Ne.equals(fe)===!1&&(t.clearColor(Re,et,tt,Ct),Ne.copy(fe))},reset:function(){U=!1,de=null,Ne.set(-1,0,0,0)}}}function s(){let U=!1,fe=null,de=null,Ne=null;return{setTest:function(Re){Re?xe(t.DEPTH_TEST):_e(t.DEPTH_TEST)},setMask:function(Re){fe!==Re&&!U&&(t.depthMask(Re),fe=Re)},setFunc:function(Re){if(de!==Re){switch(Re){case oR:t.depthFunc(t.NEVER);break;case aR:t.depthFunc(t.ALWAYS);break;case lR:t.depthFunc(t.LESS);break;case ou:t.depthFunc(t.LEQUAL);break;case cR:t.depthFunc(t.EQUAL);break;case uR:t.depthFunc(t.GEQUAL);break;case fR:t.depthFunc(t.GREATER);break;case dR:t.depthFunc(t.NOTEQUAL);break;default:t.depthFunc(t.LEQUAL)}de=Re}},setLocked:function(Re){U=Re},setClear:function(Re){Ne!==Re&&(t.clearDepth(Re),Ne=Re)},reset:function(){U=!1,fe=null,de=null,Ne=null}}}function o(){let U=!1,fe=null,de=null,Ne=null,Re=null,et=null,tt=null,Ct=null,Xt=null;return{setTest:function(ot){U||(ot?xe(t.STENCIL_TEST):_e(t.STENCIL_TEST))},setMask:function(ot){fe!==ot&&!U&&(t.stencilMask(ot),fe=ot)},setFunc:function(ot,$t,ti){(de!==ot||Ne!==$t||Re!==ti)&&(t.stencilFunc(ot,$t,ti),de=ot,Ne=$t,Re=ti)},setOp:function(ot,$t,ti){(et!==ot||tt!==$t||Ct!==ti)&&(t.stencilOp(ot,$t,ti),et=ot,tt=$t,Ct=ti)},setLocked:function(ot){U=ot},setClear:function(ot){Xt!==ot&&(t.clearStencil(ot),Xt=ot)},reset:function(){U=!1,fe=null,de=null,Ne=null,Re=null,et=null,tt=null,Ct=null,Xt=null}}}const a=new r,l=new s,c=new o,f=new WeakMap,h=new WeakMap;let u={},p={},v=new WeakMap,g=[],m=null,d=!1,x=null,_=null,S=null,A=null,E=null,y=null,D=null,M=new Ke(0,0,0),T=0,H=!1,F=null,Q=null,L=null,k=null,V=null;const Z=t.getParameter(t.MAX_COMBINED_TEXTURE_IMAGE_UNITS);let N=!1,z=0;const W=t.getParameter(t.VERSION);W.indexOf("WebGL")!==-1?(z=parseFloat(/^WebGL (\d)/.exec(W)[1]),N=z>=1):W.indexOf("OpenGL ES")!==-1&&(z=parseFloat(/^OpenGL ES (\d)/.exec(W)[1]),N=z>=2);let ee=null,ne={};const O=t.getParameter(t.SCISSOR_BOX),X=t.getParameter(t.VIEWPORT),J=new Dt().fromArray(O),ie=new Dt().fromArray(X);function te(U,fe,de,Ne){const Re=new Uint8Array(4),et=t.createTexture();t.bindTexture(U,et),t.texParameteri(U,t.TEXTURE_MIN_FILTER,t.NEAREST),t.texParameteri(U,t.TEXTURE_MAG_FILTER,t.NEAREST);for(let tt=0;tt<de;tt++)i&&(U===t.TEXTURE_3D||U===t.TEXTURE_2D_ARRAY)?t.texImage3D(fe,0,t.RGBA,1,1,Ne,0,t.RGBA,t.UNSIGNED_BYTE,Re):t.texImage2D(fe+tt,0,t.RGBA,1,1,0,t.RGBA,t.UNSIGNED_BYTE,Re);return et}const pe={};pe[t.TEXTURE_2D]=te(t.TEXTURE_2D,t.TEXTURE_2D,1),pe[t.TEXTURE_CUBE_MAP]=te(t.TEXTURE_CUBE_MAP,t.TEXTURE_CUBE_MAP_POSITIVE_X,6),i&&(pe[t.TEXTURE_2D_ARRAY]=te(t.TEXTURE_2D_ARRAY,t.TEXTURE_2D_ARRAY,1,1),pe[t.TEXTURE_3D]=te(t.TEXTURE_3D,t.TEXTURE_3D,1,1)),a.setClear(0,0,0,1),l.setClear(1),c.setClear(0),xe(t.DEPTH_TEST),l.setFunc(ou),Ae(!1),R(hv),xe(t.CULL_FACE),we(yr);function xe(U){u[U]!==!0&&(t.enable(U),u[U]=!0)}function _e(U){u[U]!==!1&&(t.disable(U),u[U]=!1)}function Ie(U,fe){return p[U]!==fe?(t.bindFramebuffer(U,fe),p[U]=fe,i&&(U===t.DRAW_FRAMEBUFFER&&(p[t.FRAMEBUFFER]=fe),U===t.FRAMEBUFFER&&(p[t.DRAW_FRAMEBUFFER]=fe)),!0):!1}function j(U,fe){let de=g,Ne=!1;if(U)if(de=v.get(fe),de===void 0&&(de=[],v.set(fe,de)),U.isWebGLMultipleRenderTargets){const Re=U.texture;if(de.length!==Re.length||de[0]!==t.COLOR_ATTACHMENT0){for(let et=0,tt=Re.length;et<tt;et++)de[et]=t.COLOR_ATTACHMENT0+et;de.length=Re.length,Ne=!0}}else de[0]!==t.COLOR_ATTACHMENT0&&(de[0]=t.COLOR_ATTACHMENT0,Ne=!0);else de[0]!==t.BACK&&(de[0]=t.BACK,Ne=!0);Ne&&(n.isWebGL2?t.drawBuffers(de):e.get("WEBGL_draw_buffers").drawBuffersWEBGL(de))}function Oe(U){return m!==U?(t.useProgram(U),m=U,!0):!1}const Ee={[Kr]:t.FUNC_ADD,[jC]:t.FUNC_SUBTRACT,[XC]:t.FUNC_REVERSE_SUBTRACT};if(i)Ee[vv]=t.MIN,Ee[_v]=t.MAX;else{const U=e.get("EXT_blend_minmax");U!==null&&(Ee[vv]=U.MIN_EXT,Ee[_v]=U.MAX_EXT)}const Le={[$C]:t.ZERO,[YC]:t.ONE,[qC]:t.SRC_COLOR,[Th]:t.SRC_ALPHA,[tR]:t.SRC_ALPHA_SATURATE,[JC]:t.DST_COLOR,[ZC]:t.DST_ALPHA,[KC]:t.ONE_MINUS_SRC_COLOR,[Ah]:t.ONE_MINUS_SRC_ALPHA,[eR]:t.ONE_MINUS_DST_COLOR,[QC]:t.ONE_MINUS_DST_ALPHA,[nR]:t.CONSTANT_COLOR,[iR]:t.ONE_MINUS_CONSTANT_COLOR,[rR]:t.CONSTANT_ALPHA,[sR]:t.ONE_MINUS_CONSTANT_ALPHA};function we(U,fe,de,Ne,Re,et,tt,Ct,Xt,ot){if(U===yr){d===!0&&(_e(t.BLEND),d=!1);return}if(d===!1&&(xe(t.BLEND),d=!0),U!==WC){if(U!==x||ot!==H){if((_!==Kr||E!==Kr)&&(t.blendEquation(t.FUNC_ADD),_=Kr,E=Kr),ot)switch(U){case So:t.blendFuncSeparate(t.ONE,t.ONE_MINUS_SRC_ALPHA,t.ONE,t.ONE_MINUS_SRC_ALPHA);break;case pv:t.blendFunc(t.ONE,t.ONE);break;case mv:t.blendFuncSeparate(t.ZERO,t.ONE_MINUS_SRC_COLOR,t.ZERO,t.ONE);break;case gv:t.blendFuncSeparate(t.ZERO,t.SRC_COLOR,t.ZERO,t.SRC_ALPHA);break;default:console.error("THREE.WebGLState: Invalid blending: ",U);break}else switch(U){case So:t.blendFuncSeparate(t.SRC_ALPHA,t.ONE_MINUS_SRC_ALPHA,t.ONE,t.ONE_MINUS_SRC_ALPHA);break;case pv:t.blendFunc(t.SRC_ALPHA,t.ONE);break;case mv:t.blendFuncSeparate(t.ZERO,t.ONE_MINUS_SRC_COLOR,t.ZERO,t.ONE);break;case gv:t.blendFunc(t.ZERO,t.SRC_COLOR);break;default:console.error("THREE.WebGLState: Invalid blending: ",U);break}S=null,A=null,y=null,D=null,M.set(0,0,0),T=0,x=U,H=ot}return}Re=Re||fe,et=et||de,tt=tt||Ne,(fe!==_||Re!==E)&&(t.blendEquationSeparate(Ee[fe],Ee[Re]),_=fe,E=Re),(de!==S||Ne!==A||et!==y||tt!==D)&&(t.blendFuncSeparate(Le[de],Le[Ne],Le[et],Le[tt]),S=de,A=Ne,y=et,D=tt),(Ct.equals(M)===!1||Xt!==T)&&(t.blendColor(Ct.r,Ct.g,Ct.b,Xt),M.copy(Ct),T=Xt),x=U,H=!1}function it(U,fe){U.side===Ai?_e(t.CULL_FACE):xe(t.CULL_FACE);let de=U.side===hn;fe&&(de=!de),Ae(de),U.blending===So&&U.transparent===!1?we(yr):we(U.blending,U.blendEquation,U.blendSrc,U.blendDst,U.blendEquationAlpha,U.blendSrcAlpha,U.blendDstAlpha,U.blendColor,U.blendAlpha,U.premultipliedAlpha),l.setFunc(U.depthFunc),l.setTest(U.depthTest),l.setMask(U.depthWrite),a.setMask(U.colorWrite);const Ne=U.stencilWrite;c.setTest(Ne),Ne&&(c.setMask(U.stencilWriteMask),c.setFunc(U.stencilFunc,U.stencilRef,U.stencilFuncMask),c.setOp(U.stencilFail,U.stencilZFail,U.stencilZPass)),$(U.polygonOffset,U.polygonOffsetFactor,U.polygonOffsetUnits),U.alphaToCoverage===!0?xe(t.SAMPLE_ALPHA_TO_COVERAGE):_e(t.SAMPLE_ALPHA_TO_COVERAGE)}function Ae(U){F!==U&&(U?t.frontFace(t.CW):t.frontFace(t.CCW),F=U)}function R(U){U!==HC?(xe(t.CULL_FACE),U!==Q&&(U===hv?t.cullFace(t.BACK):U===GC?t.cullFace(t.FRONT):t.cullFace(t.FRONT_AND_BACK))):_e(t.CULL_FACE),Q=U}function w(U){U!==L&&(N&&t.lineWidth(U),L=U)}function $(U,fe,de){U?(xe(t.POLYGON_OFFSET_FILL),(k!==fe||V!==de)&&(t.polygonOffset(fe,de),k=fe,V=de)):_e(t.POLYGON_OFFSET_FILL)}function ae(U){U?xe(t.SCISSOR_TEST):_e(t.SCISSOR_TEST)}function se(U){U===void 0&&(U=t.TEXTURE0+Z-1),ee!==U&&(t.activeTexture(U),ee=U)}function le(U,fe,de){de===void 0&&(ee===null?de=t.TEXTURE0+Z-1:de=ee);let Ne=ne[de];Ne===void 0&&(Ne={type:void 0,texture:void 0},ne[de]=Ne),(Ne.type!==U||Ne.texture!==fe)&&(ee!==de&&(t.activeTexture(de),ee=de),t.bindTexture(U,fe||pe[U]),Ne.type=U,Ne.texture=fe)}function be(){const U=ne[ee];U!==void 0&&U.type!==void 0&&(t.bindTexture(U.type,null),U.type=void 0,U.texture=void 0)}function ve(){try{t.compressedTexImage2D.apply(t,arguments)}catch(U){console.error("THREE.WebGLState:",U)}}function Me(){try{t.compressedTexImage3D.apply(t,arguments)}catch(U){console.error("THREE.WebGLState:",U)}}function De(){try{t.texSubImage2D.apply(t,arguments)}catch(U){console.error("THREE.WebGLState:",U)}}function Be(){try{t.texSubImage3D.apply(t,arguments)}catch(U){console.error("THREE.WebGLState:",U)}}function oe(){try{t.compressedTexSubImage2D.apply(t,arguments)}catch(U){console.error("THREE.WebGLState:",U)}}function Ze(){try{t.compressedTexSubImage3D.apply(t,arguments)}catch(U){console.error("THREE.WebGLState:",U)}}function P(){try{t.texStorage2D.apply(t,arguments)}catch(U){console.error("THREE.WebGLState:",U)}}function re(){try{t.texStorage3D.apply(t,arguments)}catch(U){console.error("THREE.WebGLState:",U)}}function me(){try{t.texImage2D.apply(t,arguments)}catch(U){console.error("THREE.WebGLState:",U)}}function ue(){try{t.texImage3D.apply(t,arguments)}catch(U){console.error("THREE.WebGLState:",U)}}function Ce(U){J.equals(U)===!1&&(t.scissor(U.x,U.y,U.z,U.w),J.copy(U))}function Xe(U){ie.equals(U)===!1&&(t.viewport(U.x,U.y,U.z,U.w),ie.copy(U))}function Qe(U,fe){let de=h.get(fe);de===void 0&&(de=new WeakMap,h.set(fe,de));let Ne=de.get(U);Ne===void 0&&(Ne=t.getUniformBlockIndex(fe,U.name),de.set(U,Ne))}function We(U,fe){const Ne=h.get(fe).get(U);f.get(fe)!==Ne&&(t.uniformBlockBinding(fe,Ne,U.__bindingPointIndex),f.set(fe,Ne))}function he(){t.disable(t.BLEND),t.disable(t.CULL_FACE),t.disable(t.DEPTH_TEST),t.disable(t.POLYGON_OFFSET_FILL),t.disable(t.SCISSOR_TEST),t.disable(t.STENCIL_TEST),t.disable(t.SAMPLE_ALPHA_TO_COVERAGE),t.blendEquation(t.FUNC_ADD),t.blendFunc(t.ONE,t.ZERO),t.blendFuncSeparate(t.ONE,t.ZERO,t.ONE,t.ZERO),t.blendColor(0,0,0,0),t.colorMask(!0,!0,!0,!0),t.clearColor(0,0,0,0),t.depthMask(!0),t.depthFunc(t.LESS),t.clearDepth(1),t.stencilMask(4294967295),t.stencilFunc(t.ALWAYS,0,4294967295),t.stencilOp(t.KEEP,t.KEEP,t.KEEP),t.clearStencil(0),t.cullFace(t.BACK),t.frontFace(t.CCW),t.polygonOffset(0,0),t.activeTexture(t.TEXTURE0),t.bindFramebuffer(t.FRAMEBUFFER,null),i===!0&&(t.bindFramebuffer(t.DRAW_FRAMEBUFFER,null),t.bindFramebuffer(t.READ_FRAMEBUFFER,null)),t.useProgram(null),t.lineWidth(1),t.scissor(0,0,t.canvas.width,t.canvas.height),t.viewport(0,0,t.canvas.width,t.canvas.height),u={},ee=null,ne={},p={},v=new WeakMap,g=[],m=null,d=!1,x=null,_=null,S=null,A=null,E=null,y=null,D=null,M=new Ke(0,0,0),T=0,H=!1,F=null,Q=null,L=null,k=null,V=null,J.set(0,0,t.canvas.width,t.canvas.height),ie.set(0,0,t.canvas.width,t.canvas.height),a.reset(),l.reset(),c.reset()}return{buffers:{color:a,depth:l,stencil:c},enable:xe,disable:_e,bindFramebuffer:Ie,drawBuffers:j,useProgram:Oe,setBlending:we,setMaterial:it,setFlipSided:Ae,setCullFace:R,setLineWidth:w,setPolygonOffset:$,setScissorTest:ae,activeTexture:se,bindTexture:le,unbindTexture:be,compressedTexImage2D:ve,compressedTexImage3D:Me,texImage2D:me,texImage3D:ue,updateUBOMapping:Qe,uniformBlockBinding:We,texStorage2D:P,texStorage3D:re,texSubImage2D:De,texSubImage3D:Be,compressedTexSubImage2D:oe,compressedTexSubImage3D:Ze,scissor:Ce,viewport:Xe,reset:he}}function BD(t,e,n,i,r,s,o){const a=r.isWebGL2,l=e.has("WEBGL_multisampled_render_to_texture")?e.get("WEBGL_multisampled_render_to_texture"):null,c=typeof navigator>"u"?!1:/OculusBrowser/g.test(navigator.userAgent),f=new WeakMap;let h;const u=new WeakMap;let p=!1;try{p=typeof OffscreenCanvas<"u"&&new OffscreenCanvas(1,1).getContext("2d")!==null}catch{}function v(R,w){return p?new OffscreenCanvas(R,w):fu("canvas")}function g(R,w,$,ae){let se=1;if((R.width>ae||R.height>ae)&&(se=ae/Math.max(R.width,R.height)),se<1||w===!0)if(typeof HTMLImageElement<"u"&&R instanceof HTMLImageElement||typeof HTMLCanvasElement<"u"&&R instanceof HTMLCanvasElement||typeof ImageBitmap<"u"&&R instanceof ImageBitmap){const le=w?Dh:Math.floor,be=le(se*R.width),ve=le(se*R.height);h===void 0&&(h=v(be,ve));const Me=$?v(be,ve):h;return Me.width=be,Me.height=ve,Me.getContext("2d").drawImage(R,0,0,be,ve),console.warn("THREE.WebGLRenderer: Texture has been resized from ("+R.width+"x"+R.height+") to ("+be+"x"+ve+")."),Me}else return"data"in R&&console.warn("THREE.WebGLRenderer: Image in DataTexture is too big ("+R.width+"x"+R.height+")."),R;return R}function m(R){return Yv(R.width)&&Yv(R.height)}function d(R){return a?!1:R.wrapS!==Xn||R.wrapT!==Xn||R.minFilter!==Kt&&R.minFilter!==Ln}function x(R,w){return R.generateMipmaps&&w&&R.minFilter!==Kt&&R.minFilter!==Ln}function _(R){t.generateMipmap(R)}function S(R,w,$,ae,se=!1){if(a===!1)return w;if(R!==null){if(t[R]!==void 0)return t[R];console.warn("THREE.WebGLRenderer: Attempt to use non-existing WebGL internal format '"+R+"'")}let le=w;if(w===t.RED&&($===t.FLOAT&&(le=t.R32F),$===t.HALF_FLOAT&&(le=t.R16F),$===t.UNSIGNED_BYTE&&(le=t.R8)),w===t.RED_INTEGER&&($===t.UNSIGNED_BYTE&&(le=t.R8UI),$===t.UNSIGNED_SHORT&&(le=t.R16UI),$===t.UNSIGNED_INT&&(le=t.R32UI),$===t.BYTE&&(le=t.R8I),$===t.SHORT&&(le=t.R16I),$===t.INT&&(le=t.R32I)),w===t.RG&&($===t.FLOAT&&(le=t.RG32F),$===t.HALF_FLOAT&&(le=t.RG16F),$===t.UNSIGNED_BYTE&&(le=t.RG8)),w===t.RGBA){const be=se?au:st.getTransfer(ae);$===t.FLOAT&&(le=t.RGBA32F),$===t.HALF_FLOAT&&(le=t.RGBA16F),$===t.UNSIGNED_BYTE&&(le=be===ct?t.SRGB8_ALPHA8:t.RGBA8),$===t.UNSIGNED_SHORT_4_4_4_4&&(le=t.RGBA4),$===t.UNSIGNED_SHORT_5_5_5_1&&(le=t.RGB5_A1)}return(le===t.R16F||le===t.R32F||le===t.RG16F||le===t.RG32F||le===t.RGBA16F||le===t.RGBA32F)&&e.get("EXT_color_buffer_float"),le}function A(R,w,$){return x(R,$)===!0||R.isFramebufferTexture&&R.minFilter!==Kt&&R.minFilter!==Ln?Math.log2(Math.max(w.width,w.height))+1:R.mipmaps!==void 0&&R.mipmaps.length>0?R.mipmaps.length:R.isCompressedTexture&&Array.isArray(R.image)?w.mipmaps.length:1}function E(R){return R===Kt||R===xv||R===Hf?t.NEAREST:t.LINEAR}function y(R){const w=R.target;w.removeEventListener("dispose",y),M(w),w.isVideoTexture&&f.delete(w)}function D(R){const w=R.target;w.removeEventListener("dispose",D),H(w)}function M(R){const w=i.get(R);if(w.__webglInit===void 0)return;const $=R.source,ae=u.get($);if(ae){const se=ae[w.__cacheKey];se.usedTimes--,se.usedTimes===0&&T(R),Object.keys(ae).length===0&&u.delete($)}i.remove(R)}function T(R){const w=i.get(R);t.deleteTexture(w.__webglTexture);const $=R.source,ae=u.get($);delete ae[w.__cacheKey],o.memory.textures--}function H(R){const w=R.texture,$=i.get(R),ae=i.get(w);if(ae.__webglTexture!==void 0&&(t.deleteTexture(ae.__webglTexture),o.memory.textures--),R.depthTexture&&R.depthTexture.dispose(),R.isWebGLCubeRenderTarget)for(let se=0;se<6;se++){if(Array.isArray($.__webglFramebuffer[se]))for(let le=0;le<$.__webglFramebuffer[se].length;le++)t.deleteFramebuffer($.__webglFramebuffer[se][le]);else t.deleteFramebuffer($.__webglFramebuffer[se]);$.__webglDepthbuffer&&t.deleteRenderbuffer($.__webglDepthbuffer[se])}else{if(Array.isArray($.__webglFramebuffer))for(let se=0;se<$.__webglFramebuffer.length;se++)t.deleteFramebuffer($.__webglFramebuffer[se]);else t.deleteFramebuffer($.__webglFramebuffer);if($.__webglDepthbuffer&&t.deleteRenderbuffer($.__webglDepthbuffer),$.__webglMultisampledFramebuffer&&t.deleteFramebuffer($.__webglMultisampledFramebuffer),$.__webglColorRenderbuffer)for(let se=0;se<$.__webglColorRenderbuffer.length;se++)$.__webglColorRenderbuffer[se]&&t.deleteRenderbuffer($.__webglColorRenderbuffer[se]);$.__webglDepthRenderbuffer&&t.deleteRenderbuffer($.__webglDepthRenderbuffer)}if(R.isWebGLMultipleRenderTargets)for(let se=0,le=w.length;se<le;se++){const be=i.get(w[se]);be.__webglTexture&&(t.deleteTexture(be.__webglTexture),o.memory.textures--),i.remove(w[se])}i.remove(w),i.remove(R)}let F=0;function Q(){F=0}function L(){const R=F;return R>=r.maxTextures&&console.warn("THREE.WebGLTextures: Trying to use "+R+" texture units while this GPU supports only "+r.maxTextures),F+=1,R}function k(R){const w=[];return w.push(R.wrapS),w.push(R.wrapT),w.push(R.wrapR||0),w.push(R.magFilter),w.push(R.minFilter),w.push(R.anisotropy),w.push(R.internalFormat),w.push(R.format),w.push(R.type),w.push(R.generateMipmaps),w.push(R.premultiplyAlpha),w.push(R.flipY),w.push(R.unpackAlignment),w.push(R.colorSpace),w.join()}function V(R,w){const $=i.get(R);if(R.isVideoTexture&&it(R),R.isRenderTargetTexture===!1&&R.version>0&&$.__version!==R.version){const ae=R.image;if(ae===null)console.warn("THREE.WebGLRenderer: Texture marked for update but no image data found.");else if(ae.complete===!1)console.warn("THREE.WebGLRenderer: Texture marked for update but image is incomplete");else{J($,R,w);return}}n.bindTexture(t.TEXTURE_2D,$.__webglTexture,t.TEXTURE0+w)}function Z(R,w){const $=i.get(R);if(R.version>0&&$.__version!==R.version){J($,R,w);return}n.bindTexture(t.TEXTURE_2D_ARRAY,$.__webglTexture,t.TEXTURE0+w)}function N(R,w){const $=i.get(R);if(R.version>0&&$.__version!==R.version){J($,R,w);return}n.bindTexture(t.TEXTURE_3D,$.__webglTexture,t.TEXTURE0+w)}function z(R,w){const $=i.get(R);if(R.version>0&&$.__version!==R.version){ie($,R,w);return}n.bindTexture(t.TEXTURE_CUBE_MAP,$.__webglTexture,t.TEXTURE0+w)}const W={[Rh]:t.REPEAT,[Xn]:t.CLAMP_TO_EDGE,[Ph]:t.MIRRORED_REPEAT},ee={[Kt]:t.NEAREST,[xv]:t.NEAREST_MIPMAP_NEAREST,[Hf]:t.NEAREST_MIPMAP_LINEAR,[Ln]:t.LINEAR,[SR]:t.LINEAR_MIPMAP_NEAREST,[qa]:t.LINEAR_MIPMAP_LINEAR},ne={[DR]:t.NEVER,[zR]:t.ALWAYS,[IR]:t.LESS,[rE]:t.LEQUAL,[UR]:t.EQUAL,[kR]:t.GEQUAL,[OR]:t.GREATER,[FR]:t.NOTEQUAL};function O(R,w,$){if($?(t.texParameteri(R,t.TEXTURE_WRAP_S,W[w.wrapS]),t.texParameteri(R,t.TEXTURE_WRAP_T,W[w.wrapT]),(R===t.TEXTURE_3D||R===t.TEXTURE_2D_ARRAY)&&t.texParameteri(R,t.TEXTURE_WRAP_R,W[w.wrapR]),t.texParameteri(R,t.TEXTURE_MAG_FILTER,ee[w.magFilter]),t.texParameteri(R,t.TEXTURE_MIN_FILTER,ee[w.minFilter])):(t.texParameteri(R,t.TEXTURE_WRAP_S,t.CLAMP_TO_EDGE),t.texParameteri(R,t.TEXTURE_WRAP_T,t.CLAMP_TO_EDGE),(R===t.TEXTURE_3D||R===t.TEXTURE_2D_ARRAY)&&t.texParameteri(R,t.TEXTURE_WRAP_R,t.CLAMP_TO_EDGE),(w.wrapS!==Xn||w.wrapT!==Xn)&&console.warn("THREE.WebGLRenderer: Texture is not power of two. Texture.wrapS and Texture.wrapT should be set to THREE.ClampToEdgeWrapping."),t.texParameteri(R,t.TEXTURE_MAG_FILTER,E(w.magFilter)),t.texParameteri(R,t.TEXTURE_MIN_FILTER,E(w.minFilter)),w.minFilter!==Kt&&w.minFilter!==Ln&&console.warn("THREE.WebGLRenderer: Texture is not power of two. Texture.minFilter should be set to THREE.NearestFilter or THREE.LinearFilter.")),w.compareFunction&&(t.texParameteri(R,t.TEXTURE_COMPARE_MODE,t.COMPARE_REF_TO_TEXTURE),t.texParameteri(R,t.TEXTURE_COMPARE_FUNC,ne[w.compareFunction])),e.has("EXT_texture_filter_anisotropic")===!0){const ae=e.get("EXT_texture_filter_anisotropic");if(w.magFilter===Kt||w.minFilter!==Hf&&w.minFilter!==qa||w.type===cr&&e.has("OES_texture_float_linear")===!1||a===!1&&w.type===Ka&&e.has("OES_texture_half_float_linear")===!1)return;(w.anisotropy>1||i.get(w).__currentAnisotropy)&&(t.texParameterf(R,ae.TEXTURE_MAX_ANISOTROPY_EXT,Math.min(w.anisotropy,r.getMaxAnisotropy())),i.get(w).__currentAnisotropy=w.anisotropy)}}function X(R,w){let $=!1;R.__webglInit===void 0&&(R.__webglInit=!0,w.addEventListener("dispose",y));const ae=w.source;let se=u.get(ae);se===void 0&&(se={},u.set(ae,se));const le=k(w);if(le!==R.__cacheKey){se[le]===void 0&&(se[le]={texture:t.createTexture(),usedTimes:0},o.memory.textures++,$=!0),se[le].usedTimes++;const be=se[R.__cacheKey];be!==void 0&&(se[R.__cacheKey].usedTimes--,be.usedTimes===0&&T(w)),R.__cacheKey=le,R.__webglTexture=se[le].texture}return $}function J(R,w,$){let ae=t.TEXTURE_2D;(w.isDataArrayTexture||w.isCompressedArrayTexture)&&(ae=t.TEXTURE_2D_ARRAY),w.isData3DTexture&&(ae=t.TEXTURE_3D);const se=X(R,w),le=w.source;n.bindTexture(ae,R.__webglTexture,t.TEXTURE0+$);const be=i.get(le);if(le.version!==be.__version||se===!0){n.activeTexture(t.TEXTURE0+$);const ve=st.getPrimaries(st.workingColorSpace),Me=w.colorSpace===Dn?null:st.getPrimaries(w.colorSpace),De=w.colorSpace===Dn||ve===Me?t.NONE:t.BROWSER_DEFAULT_WEBGL;t.pixelStorei(t.UNPACK_FLIP_Y_WEBGL,w.flipY),t.pixelStorei(t.UNPACK_PREMULTIPLY_ALPHA_WEBGL,w.premultiplyAlpha),t.pixelStorei(t.UNPACK_ALIGNMENT,w.unpackAlignment),t.pixelStorei(t.UNPACK_COLORSPACE_CONVERSION_WEBGL,De);const Be=d(w)&&m(w.image)===!1;let oe=g(w.image,Be,!1,r.maxTextureSize);oe=Ae(w,oe);const Ze=m(oe)||a,P=s.convert(w.format,w.colorSpace);let re=s.convert(w.type),me=S(w.internalFormat,P,re,w.colorSpace,w.isVideoTexture);O(ae,w,Ze);let ue;const Ce=w.mipmaps,Xe=a&&w.isVideoTexture!==!0&&me!==tE,Qe=be.__version===void 0||se===!0,We=A(w,oe,Ze);if(w.isDepthTexture)me=t.DEPTH_COMPONENT,a?w.type===cr?me=t.DEPTH_COMPONENT32F:w.type===lr?me=t.DEPTH_COMPONENT24:w.type===os?me=t.DEPTH24_STENCIL8:me=t.DEPTH_COMPONENT16:w.type===cr&&console.error("WebGLRenderer: Floating point depth texture requires WebGL2."),w.format===as&&me===t.DEPTH_COMPONENT&&w.type!==im&&w.type!==lr&&(console.warn("THREE.WebGLRenderer: Use UnsignedShortType or UnsignedIntType for DepthFormat DepthTexture."),w.type=lr,re=s.convert(w.type)),w.format===Uo&&me===t.DEPTH_COMPONENT&&(me=t.DEPTH_STENCIL,w.type!==os&&(console.warn("THREE.WebGLRenderer: Use UnsignedInt248Type for DepthStencilFormat DepthTexture."),w.type=os,re=s.convert(w.type))),Qe&&(Xe?n.texStorage2D(t.TEXTURE_2D,1,me,oe.width,oe.height):n.texImage2D(t.TEXTURE_2D,0,me,oe.width,oe.height,0,P,re,null));else if(w.isDataTexture)if(Ce.length>0&&Ze){Xe&&Qe&&n.texStorage2D(t.TEXTURE_2D,We,me,Ce[0].width,Ce[0].height);for(let he=0,U=Ce.length;he<U;he++)ue=Ce[he],Xe?n.texSubImage2D(t.TEXTURE_2D,he,0,0,ue.width,ue.height,P,re,ue.data):n.texImage2D(t.TEXTURE_2D,he,me,ue.width,ue.height,0,P,re,ue.data);w.generateMipmaps=!1}else Xe?(Qe&&n.texStorage2D(t.TEXTURE_2D,We,me,oe.width,oe.height),n.texSubImage2D(t.TEXTURE_2D,0,0,0,oe.width,oe.height,P,re,oe.data)):n.texImage2D(t.TEXTURE_2D,0,me,oe.width,oe.height,0,P,re,oe.data);else if(w.isCompressedTexture)if(w.isCompressedArrayTexture){Xe&&Qe&&n.texStorage3D(t.TEXTURE_2D_ARRAY,We,me,Ce[0].width,Ce[0].height,oe.depth);for(let he=0,U=Ce.length;he<U;he++)ue=Ce[he],w.format!==$n?P!==null?Xe?n.compressedTexSubImage3D(t.TEXTURE_2D_ARRAY,he,0,0,0,ue.width,ue.height,oe.depth,P,ue.data,0,0):n.compressedTexImage3D(t.TEXTURE_2D_ARRAY,he,me,ue.width,ue.height,oe.depth,0,ue.data,0,0):console.warn("THREE.WebGLRenderer: Attempt to load unsupported compressed texture format in .uploadTexture()"):Xe?n.texSubImage3D(t.TEXTURE_2D_ARRAY,he,0,0,0,ue.width,ue.height,oe.depth,P,re,ue.data):n.texImage3D(t.TEXTURE_2D_ARRAY,he,me,ue.width,ue.height,oe.depth,0,P,re,ue.data)}else{Xe&&Qe&&n.texStorage2D(t.TEXTURE_2D,We,me,Ce[0].width,Ce[0].height);for(let he=0,U=Ce.length;he<U;he++)ue=Ce[he],w.format!==$n?P!==null?Xe?n.compressedTexSubImage2D(t.TEXTURE_2D,he,0,0,ue.width,ue.height,P,ue.data):n.compressedTexImage2D(t.TEXTURE_2D,he,me,ue.width,ue.height,0,ue.data):console.warn("THREE.WebGLRenderer: Attempt to load unsupported compressed texture format in .uploadTexture()"):Xe?n.texSubImage2D(t.TEXTURE_2D,he,0,0,ue.width,ue.height,P,re,ue.data):n.texImage2D(t.TEXTURE_2D,he,me,ue.width,ue.height,0,P,re,ue.data)}else if(w.isDataArrayTexture)Xe?(Qe&&n.texStorage3D(t.TEXTURE_2D_ARRAY,We,me,oe.width,oe.height,oe.depth),n.texSubImage3D(t.TEXTURE_2D_ARRAY,0,0,0,0,oe.width,oe.height,oe.depth,P,re,oe.data)):n.texImage3D(t.TEXTURE_2D_ARRAY,0,me,oe.width,oe.height,oe.depth,0,P,re,oe.data);else if(w.isData3DTexture)Xe?(Qe&&n.texStorage3D(t.TEXTURE_3D,We,me,oe.width,oe.height,oe.depth),n.texSubImage3D(t.TEXTURE_3D,0,0,0,0,oe.width,oe.height,oe.depth,P,re,oe.data)):n.texImage3D(t.TEXTURE_3D,0,me,oe.width,oe.height,oe.depth,0,P,re,oe.data);else if(w.isFramebufferTexture){if(Qe)if(Xe)n.texStorage2D(t.TEXTURE_2D,We,me,oe.width,oe.height);else{let he=oe.width,U=oe.height;for(let fe=0;fe<We;fe++)n.texImage2D(t.TEXTURE_2D,fe,me,he,U,0,P,re,null),he>>=1,U>>=1}}else if(Ce.length>0&&Ze){Xe&&Qe&&n.texStorage2D(t.TEXTURE_2D,We,me,Ce[0].width,Ce[0].height);for(let he=0,U=Ce.length;he<U;he++)ue=Ce[he],Xe?n.texSubImage2D(t.TEXTURE_2D,he,0,0,P,re,ue):n.texImage2D(t.TEXTURE_2D,he,me,P,re,ue);w.generateMipmaps=!1}else Xe?(Qe&&n.texStorage2D(t.TEXTURE_2D,We,me,oe.width,oe.height),n.texSubImage2D(t.TEXTURE_2D,0,0,0,P,re,oe)):n.texImage2D(t.TEXTURE_2D,0,me,P,re,oe);x(w,Ze)&&_(ae),be.__version=le.version,w.onUpdate&&w.onUpdate(w)}R.__version=w.version}function ie(R,w,$){if(w.image.length!==6)return;const ae=X(R,w),se=w.source;n.bindTexture(t.TEXTURE_CUBE_MAP,R.__webglTexture,t.TEXTURE0+$);const le=i.get(se);if(se.version!==le.__version||ae===!0){n.activeTexture(t.TEXTURE0+$);const be=st.getPrimaries(st.workingColorSpace),ve=w.colorSpace===Dn?null:st.getPrimaries(w.colorSpace),Me=w.colorSpace===Dn||be===ve?t.NONE:t.BROWSER_DEFAULT_WEBGL;t.pixelStorei(t.UNPACK_FLIP_Y_WEBGL,w.flipY),t.pixelStorei(t.UNPACK_PREMULTIPLY_ALPHA_WEBGL,w.premultiplyAlpha),t.pixelStorei(t.UNPACK_ALIGNMENT,w.unpackAlignment),t.pixelStorei(t.UNPACK_COLORSPACE_CONVERSION_WEBGL,Me);const De=w.isCompressedTexture||w.image[0].isCompressedTexture,Be=w.image[0]&&w.image[0].isDataTexture,oe=[];for(let he=0;he<6;he++)!De&&!Be?oe[he]=g(w.image[he],!1,!0,r.maxCubemapSize):oe[he]=Be?w.image[he].image:w.image[he],oe[he]=Ae(w,oe[he]);const Ze=oe[0],P=m(Ze)||a,re=s.convert(w.format,w.colorSpace),me=s.convert(w.type),ue=S(w.internalFormat,re,me,w.colorSpace),Ce=a&&w.isVideoTexture!==!0,Xe=le.__version===void 0||ae===!0;let Qe=A(w,Ze,P);O(t.TEXTURE_CUBE_MAP,w,P);let We;if(De){Ce&&Xe&&n.texStorage2D(t.TEXTURE_CUBE_MAP,Qe,ue,Ze.width,Ze.height);for(let he=0;he<6;he++){We=oe[he].mipmaps;for(let U=0;U<We.length;U++){const fe=We[U];w.format!==$n?re!==null?Ce?n.compressedTexSubImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,U,0,0,fe.width,fe.height,re,fe.data):n.compressedTexImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,U,ue,fe.width,fe.height,0,fe.data):console.warn("THREE.WebGLRenderer: Attempt to load unsupported compressed texture format in .setTextureCube()"):Ce?n.texSubImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,U,0,0,fe.width,fe.height,re,me,fe.data):n.texImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,U,ue,fe.width,fe.height,0,re,me,fe.data)}}}else{We=w.mipmaps,Ce&&Xe&&(We.length>0&&Qe++,n.texStorage2D(t.TEXTURE_CUBE_MAP,Qe,ue,oe[0].width,oe[0].height));for(let he=0;he<6;he++)if(Be){Ce?n.texSubImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,0,0,0,oe[he].width,oe[he].height,re,me,oe[he].data):n.texImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,0,ue,oe[he].width,oe[he].height,0,re,me,oe[he].data);for(let U=0;U<We.length;U++){const de=We[U].image[he].image;Ce?n.texSubImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,U+1,0,0,de.width,de.height,re,me,de.data):n.texImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,U+1,ue,de.width,de.height,0,re,me,de.data)}}else{Ce?n.texSubImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,0,0,0,re,me,oe[he]):n.texImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,0,ue,re,me,oe[he]);for(let U=0;U<We.length;U++){const fe=We[U];Ce?n.texSubImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,U+1,0,0,re,me,fe.image[he]):n.texImage2D(t.TEXTURE_CUBE_MAP_POSITIVE_X+he,U+1,ue,re,me,fe.image[he])}}}x(w,P)&&_(t.TEXTURE_CUBE_MAP),le.__version=se.version,w.onUpdate&&w.onUpdate(w)}R.__version=w.version}function te(R,w,$,ae,se,le){const be=s.convert($.format,$.colorSpace),ve=s.convert($.type),Me=S($.internalFormat,be,ve,$.colorSpace);if(!i.get(w).__hasExternalTextures){const Be=Math.max(1,w.width>>le),oe=Math.max(1,w.height>>le);se===t.TEXTURE_3D||se===t.TEXTURE_2D_ARRAY?n.texImage3D(se,le,Me,Be,oe,w.depth,0,be,ve,null):n.texImage2D(se,le,Me,Be,oe,0,be,ve,null)}n.bindFramebuffer(t.FRAMEBUFFER,R),we(w)?l.framebufferTexture2DMultisampleEXT(t.FRAMEBUFFER,ae,se,i.get($).__webglTexture,0,Le(w)):(se===t.TEXTURE_2D||se>=t.TEXTURE_CUBE_MAP_POSITIVE_X&&se<=t.TEXTURE_CUBE_MAP_NEGATIVE_Z)&&t.framebufferTexture2D(t.FRAMEBUFFER,ae,se,i.get($).__webglTexture,le),n.bindFramebuffer(t.FRAMEBUFFER,null)}function pe(R,w,$){if(t.bindRenderbuffer(t.RENDERBUFFER,R),w.depthBuffer&&!w.stencilBuffer){let ae=a===!0?t.DEPTH_COMPONENT24:t.DEPTH_COMPONENT16;if($||we(w)){const se=w.depthTexture;se&&se.isDepthTexture&&(se.type===cr?ae=t.DEPTH_COMPONENT32F:se.type===lr&&(ae=t.DEPTH_COMPONENT24));const le=Le(w);we(w)?l.renderbufferStorageMultisampleEXT(t.RENDERBUFFER,le,ae,w.width,w.height):t.renderbufferStorageMultisample(t.RENDERBUFFER,le,ae,w.width,w.height)}else t.renderbufferStorage(t.RENDERBUFFER,ae,w.width,w.height);t.framebufferRenderbuffer(t.FRAMEBUFFER,t.DEPTH_ATTACHMENT,t.RENDERBUFFER,R)}else if(w.depthBuffer&&w.stencilBuffer){const ae=Le(w);$&&we(w)===!1?t.renderbufferStorageMultisample(t.RENDERBUFFER,ae,t.DEPTH24_STENCIL8,w.width,w.height):we(w)?l.renderbufferStorageMultisampleEXT(t.RENDERBUFFER,ae,t.DEPTH24_STENCIL8,w.width,w.height):t.renderbufferStorage(t.RENDERBUFFER,t.DEPTH_STENCIL,w.width,w.height),t.framebufferRenderbuffer(t.FRAMEBUFFER,t.DEPTH_STENCIL_ATTACHMENT,t.RENDERBUFFER,R)}else{const ae=w.isWebGLMultipleRenderTargets===!0?w.texture:[w.texture];for(let se=0;se<ae.length;se++){const le=ae[se],be=s.convert(le.format,le.colorSpace),ve=s.convert(le.type),Me=S(le.internalFormat,be,ve,le.colorSpace),De=Le(w);$&&we(w)===!1?t.renderbufferStorageMultisample(t.RENDERBUFFER,De,Me,w.width,w.height):we(w)?l.renderbufferStorageMultisampleEXT(t.RENDERBUFFER,De,Me,w.width,w.height):t.renderbufferStorage(t.RENDERBUFFER,Me,w.width,w.height)}}t.bindRenderbuffer(t.RENDERBUFFER,null)}function xe(R,w){if(w&&w.isWebGLCubeRenderTarget)throw new Error("Depth Texture with cube render targets is not supported");if(n.bindFramebuffer(t.FRAMEBUFFER,R),!(w.depthTexture&&w.depthTexture.isDepthTexture))throw new Error("renderTarget.depthTexture must be an instance of THREE.DepthTexture");(!i.get(w.depthTexture).__webglTexture||w.depthTexture.image.width!==w.width||w.depthTexture.image.height!==w.height)&&(w.depthTexture.image.width=w.width,w.depthTexture.image.height=w.height,w.depthTexture.needsUpdate=!0),V(w.depthTexture,0);const ae=i.get(w.depthTexture).__webglTexture,se=Le(w);if(w.depthTexture.format===as)we(w)?l.framebufferTexture2DMultisampleEXT(t.FRAMEBUFFER,t.DEPTH_ATTACHMENT,t.TEXTURE_2D,ae,0,se):t.framebufferTexture2D(t.FRAMEBUFFER,t.DEPTH_ATTACHMENT,t.TEXTURE_2D,ae,0);else if(w.depthTexture.format===Uo)we(w)?l.framebufferTexture2DMultisampleEXT(t.FRAMEBUFFER,t.DEPTH_STENCIL_ATTACHMENT,t.TEXTURE_2D,ae,0,se):t.framebufferTexture2D(t.FRAMEBUFFER,t.DEPTH_STENCIL_ATTACHMENT,t.TEXTURE_2D,ae,0);else throw new Error("Unknown depthTexture format")}function _e(R){const w=i.get(R),$=R.isWebGLCubeRenderTarget===!0;if(R.depthTexture&&!w.__autoAllocateDepthBuffer){if($)throw new Error("target.depthTexture not supported in Cube render targets");xe(w.__webglFramebuffer,R)}else if($){w.__webglDepthbuffer=[];for(let ae=0;ae<6;ae++)n.bindFramebuffer(t.FRAMEBUFFER,w.__webglFramebuffer[ae]),w.__webglDepthbuffer[ae]=t.createRenderbuffer(),pe(w.__webglDepthbuffer[ae],R,!1)}else n.bindFramebuffer(t.FRAMEBUFFER,w.__webglFramebuffer),w.__webglDepthbuffer=t.createRenderbuffer(),pe(w.__webglDepthbuffer,R,!1);n.bindFramebuffer(t.FRAMEBUFFER,null)}function Ie(R,w,$){const ae=i.get(R);w!==void 0&&te(ae.__webglFramebuffer,R,R.texture,t.COLOR_ATTACHMENT0,t.TEXTURE_2D,0),$!==void 0&&_e(R)}function j(R){const w=R.texture,$=i.get(R),ae=i.get(w);R.addEventListener("dispose",D),R.isWebGLMultipleRenderTargets!==!0&&(ae.__webglTexture===void 0&&(ae.__webglTexture=t.createTexture()),ae.__version=w.version,o.memory.textures++);const se=R.isWebGLCubeRenderTarget===!0,le=R.isWebGLMultipleRenderTargets===!0,be=m(R)||a;if(se){$.__webglFramebuffer=[];for(let ve=0;ve<6;ve++)if(a&&w.mipmaps&&w.mipmaps.length>0){$.__webglFramebuffer[ve]=[];for(let Me=0;Me<w.mipmaps.length;Me++)$.__webglFramebuffer[ve][Me]=t.createFramebuffer()}else $.__webglFramebuffer[ve]=t.createFramebuffer()}else{if(a&&w.mipmaps&&w.mipmaps.length>0){$.__webglFramebuffer=[];for(let ve=0;ve<w.mipmaps.length;ve++)$.__webglFramebuffer[ve]=t.createFramebuffer()}else $.__webglFramebuffer=t.createFramebuffer();if(le)if(r.drawBuffers){const ve=R.texture;for(let Me=0,De=ve.length;Me<De;Me++){const Be=i.get(ve[Me]);Be.__webglTexture===void 0&&(Be.__webglTexture=t.createTexture(),o.memory.textures++)}}else console.warn("THREE.WebGLRenderer: WebGLMultipleRenderTargets can only be used with WebGL2 or WEBGL_draw_buffers extension.");if(a&&R.samples>0&&we(R)===!1){const ve=le?w:[w];$.__webglMultisampledFramebuffer=t.createFramebuffer(),$.__webglColorRenderbuffer=[],n.bindFramebuffer(t.FRAMEBUFFER,$.__webglMultisampledFramebuffer);for(let Me=0;Me<ve.length;Me++){const De=ve[Me];$.__webglColorRenderbuffer[Me]=t.createRenderbuffer(),t.bindRenderbuffer(t.RENDERBUFFER,$.__webglColorRenderbuffer[Me]);const Be=s.convert(De.format,De.colorSpace),oe=s.convert(De.type),Ze=S(De.internalFormat,Be,oe,De.colorSpace,R.isXRRenderTarget===!0),P=Le(R);t.renderbufferStorageMultisample(t.RENDERBUFFER,P,Ze,R.width,R.height),t.framebufferRenderbuffer(t.FRAMEBUFFER,t.COLOR_ATTACHMENT0+Me,t.RENDERBUFFER,$.__webglColorRenderbuffer[Me])}t.bindRenderbuffer(t.RENDERBUFFER,null),R.depthBuffer&&($.__webglDepthRenderbuffer=t.createRenderbuffer(),pe($.__webglDepthRenderbuffer,R,!0)),n.bindFramebuffer(t.FRAMEBUFFER,null)}}if(se){n.bindTexture(t.TEXTURE_CUBE_MAP,ae.__webglTexture),O(t.TEXTURE_CUBE_MAP,w,be);for(let ve=0;ve<6;ve++)if(a&&w.mipmaps&&w.mipmaps.length>0)for(let Me=0;Me<w.mipmaps.length;Me++)te($.__webglFramebuffer[ve][Me],R,w,t.COLOR_ATTACHMENT0,t.TEXTURE_CUBE_MAP_POSITIVE_X+ve,Me);else te($.__webglFramebuffer[ve],R,w,t.COLOR_ATTACHMENT0,t.TEXTURE_CUBE_MAP_POSITIVE_X+ve,0);x(w,be)&&_(t.TEXTURE_CUBE_MAP),n.unbindTexture()}else if(le){const ve=R.texture;for(let Me=0,De=ve.length;Me<De;Me++){const Be=ve[Me],oe=i.get(Be);n.bindTexture(t.TEXTURE_2D,oe.__webglTexture),O(t.TEXTURE_2D,Be,be),te($.__webglFramebuffer,R,Be,t.COLOR_ATTACHMENT0+Me,t.TEXTURE_2D,0),x(Be,be)&&_(t.TEXTURE_2D)}n.unbindTexture()}else{let ve=t.TEXTURE_2D;if((R.isWebGL3DRenderTarget||R.isWebGLArrayRenderTarget)&&(a?ve=R.isWebGL3DRenderTarget?t.TEXTURE_3D:t.TEXTURE_2D_ARRAY:console.error("THREE.WebGLTextures: THREE.Data3DTexture and THREE.DataArrayTexture only supported with WebGL2.")),n.bindTexture(ve,ae.__webglTexture),O(ve,w,be),a&&w.mipmaps&&w.mipmaps.length>0)for(let Me=0;Me<w.mipmaps.length;Me++)te($.__webglFramebuffer[Me],R,w,t.COLOR_ATTACHMENT0,ve,Me);else te($.__webglFramebuffer,R,w,t.COLOR_ATTACHMENT0,ve,0);x(w,be)&&_(ve),n.unbindTexture()}R.depthBuffer&&_e(R)}function Oe(R){const w=m(R)||a,$=R.isWebGLMultipleRenderTargets===!0?R.texture:[R.texture];for(let ae=0,se=$.length;ae<se;ae++){const le=$[ae];if(x(le,w)){const be=R.isWebGLCubeRenderTarget?t.TEXTURE_CUBE_MAP:t.TEXTURE_2D,ve=i.get(le).__webglTexture;n.bindTexture(be,ve),_(be),n.unbindTexture()}}}function Ee(R){if(a&&R.samples>0&&we(R)===!1){const w=R.isWebGLMultipleRenderTargets?R.texture:[R.texture],$=R.width,ae=R.height;let se=t.COLOR_BUFFER_BIT;const le=[],be=R.stencilBuffer?t.DEPTH_STENCIL_ATTACHMENT:t.DEPTH_ATTACHMENT,ve=i.get(R),Me=R.isWebGLMultipleRenderTargets===!0;if(Me)for(let De=0;De<w.length;De++)n.bindFramebuffer(t.FRAMEBUFFER,ve.__webglMultisampledFramebuffer),t.framebufferRenderbuffer(t.FRAMEBUFFER,t.COLOR_ATTACHMENT0+De,t.RENDERBUFFER,null),n.bindFramebuffer(t.FRAMEBUFFER,ve.__webglFramebuffer),t.framebufferTexture2D(t.DRAW_FRAMEBUFFER,t.COLOR_ATTACHMENT0+De,t.TEXTURE_2D,null,0);n.bindFramebuffer(t.READ_FRAMEBUFFER,ve.__webglMultisampledFramebuffer),n.bindFramebuffer(t.DRAW_FRAMEBUFFER,ve.__webglFramebuffer);for(let De=0;De<w.length;De++){le.push(t.COLOR_ATTACHMENT0+De),R.depthBuffer&&le.push(be);const Be=ve.__ignoreDepthValues!==void 0?ve.__ignoreDepthValues:!1;if(Be===!1&&(R.depthBuffer&&(se|=t.DEPTH_BUFFER_BIT),R.stencilBuffer&&(se|=t.STENCIL_BUFFER_BIT)),Me&&t.framebufferRenderbuffer(t.READ_FRAMEBUFFER,t.COLOR_ATTACHMENT0,t.RENDERBUFFER,ve.__webglColorRenderbuffer[De]),Be===!0&&(t.invalidateFramebuffer(t.READ_FRAMEBUFFER,[be]),t.invalidateFramebuffer(t.DRAW_FRAMEBUFFER,[be])),Me){const oe=i.get(w[De]).__webglTexture;t.framebufferTexture2D(t.DRAW_FRAMEBUFFER,t.COLOR_ATTACHMENT0,t.TEXTURE_2D,oe,0)}t.blitFramebuffer(0,0,$,ae,0,0,$,ae,se,t.NEAREST),c&&t.invalidateFramebuffer(t.READ_FRAMEBUFFER,le)}if(n.bindFramebuffer(t.READ_FRAMEBUFFER,null),n.bindFramebuffer(t.DRAW_FRAMEBUFFER,null),Me)for(let De=0;De<w.length;De++){n.bindFramebuffer(t.FRAMEBUFFER,ve.__webglMultisampledFramebuffer),t.framebufferRenderbuffer(t.FRAMEBUFFER,t.COLOR_ATTACHMENT0+De,t.RENDERBUFFER,ve.__webglColorRenderbuffer[De]);const Be=i.get(w[De]).__webglTexture;n.bindFramebuffer(t.FRAMEBUFFER,ve.__webglFramebuffer),t.framebufferTexture2D(t.DRAW_FRAMEBUFFER,t.COLOR_ATTACHMENT0+De,t.TEXTURE_2D,Be,0)}n.bindFramebuffer(t.DRAW_FRAMEBUFFER,ve.__webglMultisampledFramebuffer)}}function Le(R){return Math.min(r.maxSamples,R.samples)}function we(R){const w=i.get(R);return a&&R.samples>0&&e.has("WEBGL_multisampled_render_to_texture")===!0&&w.__useRenderToTexture!==!1}function it(R){const w=o.render.frame;f.get(R)!==w&&(f.set(R,w),R.update())}function Ae(R,w){const $=R.colorSpace,ae=R.format,se=R.type;return R.isCompressedTexture===!0||R.isVideoTexture===!0||R.format===Lh||$!==Bi&&$!==Dn&&(st.getTransfer($)===ct?a===!1?e.has("EXT_sRGB")===!0&&ae===$n?(R.format=Lh,R.minFilter=Ln,R.generateMipmaps=!1):w=oE.sRGBToLinear(w):(ae!==$n||se!==Er)&&console.warn("THREE.WebGLTextures: sRGB encoded textures have to use RGBAFormat and UnsignedByteType."):console.error("THREE.WebGLTextures: Unsupported texture color space:",$)),w}this.allocateTextureUnit=L,this.resetTextureUnits=Q,this.setTexture2D=V,this.setTexture2DArray=Z,this.setTexture3D=N,this.setTextureCube=z,this.rebindTextures=Ie,this.setupRenderTarget=j,this.updateRenderTargetMipmap=Oe,this.updateMultisampleRenderTarget=Ee,this.setupDepthRenderbuffer=_e,this.setupFrameBufferTexture=te,this.useMultisampledRTT=we}function HD(t,e,n){const i=n.isWebGL2;function r(s,o=Dn){let a;const l=st.getTransfer(o);if(s===Er)return t.UNSIGNED_BYTE;if(s===KS)return t.UNSIGNED_SHORT_4_4_4_4;if(s===ZS)return t.UNSIGNED_SHORT_5_5_5_1;if(s===ER)return t.BYTE;if(s===MR)return t.SHORT;if(s===im)return t.UNSIGNED_SHORT;if(s===qS)return t.INT;if(s===lr)return t.UNSIGNED_INT;if(s===cr)return t.FLOAT;if(s===Ka)return i?t.HALF_FLOAT:(a=e.get("OES_texture_half_float"),a!==null?a.HALF_FLOAT_OES:null);if(s===wR)return t.ALPHA;if(s===$n)return t.RGBA;if(s===TR)return t.LUMINANCE;if(s===AR)return t.LUMINANCE_ALPHA;if(s===as)return t.DEPTH_COMPONENT;if(s===Uo)return t.DEPTH_STENCIL;if(s===Lh)return a=e.get("EXT_sRGB"),a!==null?a.SRGB_ALPHA_EXT:null;if(s===bR)return t.RED;if(s===QS)return t.RED_INTEGER;if(s===CR)return t.RG;if(s===JS)return t.RG_INTEGER;if(s===eE)return t.RGBA_INTEGER;if(s===Gf||s===Vf||s===Wf||s===jf)if(l===ct)if(a=e.get("WEBGL_compressed_texture_s3tc_srgb"),a!==null){if(s===Gf)return a.COMPRESSED_SRGB_S3TC_DXT1_EXT;if(s===Vf)return a.COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT;if(s===Wf)return a.COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT;if(s===jf)return a.COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT}else return null;else if(a=e.get("WEBGL_compressed_texture_s3tc"),a!==null){if(s===Gf)return a.COMPRESSED_RGB_S3TC_DXT1_EXT;if(s===Vf)return a.COMPRESSED_RGBA_S3TC_DXT1_EXT;if(s===Wf)return a.COMPRESSED_RGBA_S3TC_DXT3_EXT;if(s===jf)return a.COMPRESSED_RGBA_S3TC_DXT5_EXT}else return null;if(s===yv||s===Sv||s===Ev||s===Mv)if(a=e.get("WEBGL_compressed_texture_pvrtc"),a!==null){if(s===yv)return a.COMPRESSED_RGB_PVRTC_4BPPV1_IMG;if(s===Sv)return a.COMPRESSED_RGB_PVRTC_2BPPV1_IMG;if(s===Ev)return a.COMPRESSED_RGBA_PVRTC_4BPPV1_IMG;if(s===Mv)return a.COMPRESSED_RGBA_PVRTC_2BPPV1_IMG}else return null;if(s===tE)return a=e.get("WEBGL_compressed_texture_etc1"),a!==null?a.COMPRESSED_RGB_ETC1_WEBGL:null;if(s===wv||s===Tv)if(a=e.get("WEBGL_compressed_texture_etc"),a!==null){if(s===wv)return l===ct?a.COMPRESSED_SRGB8_ETC2:a.COMPRESSED_RGB8_ETC2;if(s===Tv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:a.COMPRESSED_RGBA8_ETC2_EAC}else return null;if(s===Av||s===bv||s===Cv||s===Rv||s===Pv||s===Lv||s===Nv||s===Dv||s===Iv||s===Uv||s===Ov||s===Fv||s===kv||s===zv)if(a=e.get("WEBGL_compressed_texture_astc"),a!==null){if(s===Av)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR:a.COMPRESSED_RGBA_ASTC_4x4_KHR;if(s===bv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_5x4_KHR:a.COMPRESSED_RGBA_ASTC_5x4_KHR;if(s===Cv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_5x5_KHR:a.COMPRESSED_RGBA_ASTC_5x5_KHR;if(s===Rv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_6x5_KHR:a.COMPRESSED_RGBA_ASTC_6x5_KHR;if(s===Pv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_6x6_KHR:a.COMPRESSED_RGBA_ASTC_6x6_KHR;if(s===Lv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_8x5_KHR:a.COMPRESSED_RGBA_ASTC_8x5_KHR;if(s===Nv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_8x6_KHR:a.COMPRESSED_RGBA_ASTC_8x6_KHR;if(s===Dv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_8x8_KHR:a.COMPRESSED_RGBA_ASTC_8x8_KHR;if(s===Iv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_10x5_KHR:a.COMPRESSED_RGBA_ASTC_10x5_KHR;if(s===Uv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_10x6_KHR:a.COMPRESSED_RGBA_ASTC_10x6_KHR;if(s===Ov)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_10x8_KHR:a.COMPRESSED_RGBA_ASTC_10x8_KHR;if(s===Fv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_10x10_KHR:a.COMPRESSED_RGBA_ASTC_10x10_KHR;if(s===kv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_12x10_KHR:a.COMPRESSED_RGBA_ASTC_12x10_KHR;if(s===zv)return l===ct?a.COMPRESSED_SRGB8_ALPHA8_ASTC_12x12_KHR:a.COMPRESSED_RGBA_ASTC_12x12_KHR}else return null;if(s===Xf||s===Bv||s===Hv)if(a=e.get("EXT_texture_compression_bptc"),a!==null){if(s===Xf)return l===ct?a.COMPRESSED_SRGB_ALPHA_BPTC_UNORM_EXT:a.COMPRESSED_RGBA_BPTC_UNORM_EXT;if(s===Bv)return a.COMPRESSED_RGB_BPTC_SIGNED_FLOAT_EXT;if(s===Hv)return a.COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT_EXT}else return null;if(s===RR||s===Gv||s===Vv||s===Wv)if(a=e.get("EXT_texture_compression_rgtc"),a!==null){if(s===Xf)return a.COMPRESSED_RED_RGTC1_EXT;if(s===Gv)return a.COMPRESSED_SIGNED_RED_RGTC1_EXT;if(s===Vv)return a.COMPRESSED_RED_GREEN_RGTC2_EXT;if(s===Wv)return a.COMPRESSED_SIGNED_RED_GREEN_RGTC2_EXT}else return null;return s===os?i?t.UNSIGNED_INT_24_8:(a=e.get("WEBGL_depth_texture"),a!==null?a.UNSIGNED_INT_24_8_WEBGL:null):t[s]!==void 0?t[s]:null}return{convert:r}}class GD extends Nn{constructor(e=[]){super(),this.isArrayCamera=!0,this.cameras=e}}class ci extends Ut{constructor(){super(),this.isGroup=!0,this.type="Group"}}const VD={type:"move"};class gd{constructor(){this._targetRay=null,this._grip=null,this._hand=null}getHandSpace(){return this._hand===null&&(this._hand=new ci,this._hand.matrixAutoUpdate=!1,this._hand.visible=!1,this._hand.joints={},this._hand.inputState={pinching:!1}),this._hand}getTargetRaySpace(){return this._targetRay===null&&(this._targetRay=new ci,this._targetRay.matrixAutoUpdate=!1,this._targetRay.visible=!1,this._targetRay.hasLinearVelocity=!1,this._targetRay.linearVelocity=new B,this._targetRay.hasAngularVelocity=!1,this._targetRay.angularVelocity=new B),this._targetRay}getGripSpace(){return this._grip===null&&(this._grip=new ci,this._grip.matrixAutoUpdate=!1,this._grip.visible=!1,this._grip.hasLinearVelocity=!1,this._grip.linearVelocity=new B,this._grip.hasAngularVelocity=!1,this._grip.angularVelocity=new B),this._grip}dispatchEvent(e){return this._targetRay!==null&&this._targetRay.dispatchEvent(e),this._grip!==null&&this._grip.dispatchEvent(e),this._hand!==null&&this._hand.dispatchEvent(e),this}connect(e){if(e&&e.hand){const n=this._hand;if(n)for(const i of e.hand.values())this._getHandJoint(n,i)}return this.dispatchEvent({type:"connected",data:e}),this}disconnect(e){return this.dispatchEvent({type:"disconnected",data:e}),this._targetRay!==null&&(this._targetRay.visible=!1),this._grip!==null&&(this._grip.visible=!1),this._hand!==null&&(this._hand.visible=!1),this}update(e,n,i){let r=null,s=null,o=null;const a=this._targetRay,l=this._grip,c=this._hand;if(e&&n.session.visibilityState!=="visible-blurred"){if(c&&e.hand){o=!0;for(const g of e.hand.values()){const m=n.getJointPose(g,i),d=this._getHandJoint(c,g);m!==null&&(d.matrix.fromArray(m.transform.matrix),d.matrix.decompose(d.position,d.rotation,d.scale),d.matrixWorldNeedsUpdate=!0,d.jointRadius=m.radius),d.visible=m!==null}const f=c.joints["index-finger-tip"],h=c.joints["thumb-tip"],u=f.position.distanceTo(h.position),p=.02,v=.005;c.inputState.pinching&&u>p+v?(c.inputState.pinching=!1,this.dispatchEvent({type:"pinchend",handedness:e.handedness,target:this})):!c.inputState.pinching&&u<=p-v&&(c.inputState.pinching=!0,this.dispatchEvent({type:"pinchstart",handedness:e.handedness,target:this}))}else l!==null&&e.gripSpace&&(s=n.getPose(e.gripSpace,i),s!==null&&(l.matrix.fromArray(s.transform.matrix),l.matrix.decompose(l.position,l.rotation,l.scale),l.matrixWorldNeedsUpdate=!0,s.linearVelocity?(l.hasLinearVelocity=!0,l.linearVelocity.copy(s.linearVelocity)):l.hasLinearVelocity=!1,s.angularVelocity?(l.hasAngularVelocity=!0,l.angularVelocity.copy(s.angularVelocity)):l.hasAngularVelocity=!1));a!==null&&(r=n.getPose(e.targetRaySpace,i),r===null&&s!==null&&(r=s),r!==null&&(a.matrix.fromArray(r.transform.matrix),a.matrix.decompose(a.position,a.rotation,a.scale),a.matrixWorldNeedsUpdate=!0,r.linearVelocity?(a.hasLinearVelocity=!0,a.linearVelocity.copy(r.linearVelocity)):a.hasLinearVelocity=!1,r.angularVelocity?(a.hasAngularVelocity=!0,a.angularVelocity.copy(r.angularVelocity)):a.hasAngularVelocity=!1,this.dispatchEvent(VD)))}return a!==null&&(a.visible=r!==null),l!==null&&(l.visible=s!==null),c!==null&&(c.visible=o!==null),this}_getHandJoint(e,n){if(e.joints[n.jointName]===void 0){const i=new ci;i.matrixAutoUpdate=!1,i.visible=!1,e.joints[n.jointName]=i,e.add(i)}return e.joints[n.jointName]}}class WD extends Es{constructor(e,n){super();const i=this;let r=null,s=1,o=null,a="local-floor",l=1,c=null,f=null,h=null,u=null,p=null,v=null;const g=n.getContextAttributes();let m=null,d=null;const x=[],_=[],S=new ze;let A=null;const E=new Nn;E.layers.enable(1),E.viewport=new Dt;const y=new Nn;y.layers.enable(2),y.viewport=new Dt;const D=[E,y],M=new GD;M.layers.enable(1),M.layers.enable(2);let T=null,H=null;this.cameraAutoUpdate=!0,this.enabled=!1,this.isPresenting=!1,this.getController=function(O){let X=x[O];return X===void 0&&(X=new gd,x[O]=X),X.getTargetRaySpace()},this.getControllerGrip=function(O){let X=x[O];return X===void 0&&(X=new gd,x[O]=X),X.getGripSpace()},this.getHand=function(O){let X=x[O];return X===void 0&&(X=new gd,x[O]=X),X.getHandSpace()};function F(O){const X=_.indexOf(O.inputSource);if(X===-1)return;const J=x[X];J!==void 0&&(J.update(O.inputSource,O.frame,c||o),J.dispatchEvent({type:O.type,data:O.inputSource}))}function Q(){r.removeEventListener("select",F),r.removeEventListener("selectstart",F),r.removeEventListener("selectend",F),r.removeEventListener("squeeze",F),r.removeEventListener("squeezestart",F),r.removeEventListener("squeezeend",F),r.removeEventListener("end",Q),r.removeEventListener("inputsourceschange",L);for(let O=0;O<x.length;O++){const X=_[O];X!==null&&(_[O]=null,x[O].disconnect(X))}T=null,H=null,e.setRenderTarget(m),p=null,u=null,h=null,r=null,d=null,ne.stop(),i.isPresenting=!1,e.setPixelRatio(A),e.setSize(S.width,S.height,!1),i.dispatchEvent({type:"sessionend"})}this.setFramebufferScaleFactor=function(O){s=O,i.isPresenting===!0&&console.warn("THREE.WebXRManager: Cannot change framebuffer scale while presenting.")},this.setReferenceSpaceType=function(O){a=O,i.isPresenting===!0&&console.warn("THREE.WebXRManager: Cannot change reference space type while presenting.")},this.getReferenceSpace=function(){return c||o},this.setReferenceSpace=function(O){c=O},this.getBaseLayer=function(){return u!==null?u:p},this.getBinding=function(){return h},this.getFrame=function(){return v},this.getSession=function(){return r},this.setSession=async function(O){if(r=O,r!==null){if(m=e.getRenderTarget(),r.addEventListener("select",F),r.addEventListener("selectstart",F),r.addEventListener("selectend",F),r.addEventListener("squeeze",F),r.addEventListener("squeezestart",F),r.addEventListener("squeezeend",F),r.addEventListener("end",Q),r.addEventListener("inputsourceschange",L),g.xrCompatible!==!0&&await n.makeXRCompatible(),A=e.getPixelRatio(),e.getSize(S),r.renderState.layers===void 0||e.capabilities.isWebGL2===!1){const X={antialias:r.renderState.layers===void 0?g.antialias:!0,alpha:!0,depth:g.depth,stencil:g.stencil,framebufferScaleFactor:s};p=new XRWebGLLayer(r,n,X),r.updateRenderState({baseLayer:p}),e.setPixelRatio(1),e.setSize(p.framebufferWidth,p.framebufferHeight,!1),d=new _s(p.framebufferWidth,p.framebufferHeight,{format:$n,type:Er,colorSpace:e.outputColorSpace,stencilBuffer:g.stencil})}else{let X=null,J=null,ie=null;g.depth&&(ie=g.stencil?n.DEPTH24_STENCIL8:n.DEPTH_COMPONENT24,X=g.stencil?Uo:as,J=g.stencil?os:lr);const te={colorFormat:n.RGBA8,depthFormat:ie,scaleFactor:s};h=new XRWebGLBinding(r,n),u=h.createProjectionLayer(te),r.updateRenderState({layers:[u]}),e.setPixelRatio(1),e.setSize(u.textureWidth,u.textureHeight,!1),d=new _s(u.textureWidth,u.textureHeight,{format:$n,type:Er,depthTexture:new xE(u.textureWidth,u.textureHeight,J,void 0,void 0,void 0,void 0,void 0,void 0,X),stencilBuffer:g.stencil,colorSpace:e.outputColorSpace,samples:g.antialias?4:0});const pe=e.properties.get(d);pe.__ignoreDepthValues=u.ignoreDepthValues}d.isXRRenderTarget=!0,this.setFoveation(l),c=null,o=await r.requestReferenceSpace(a),ne.setContext(r),ne.start(),i.isPresenting=!0,i.dispatchEvent({type:"sessionstart"})}},this.getEnvironmentBlendMode=function(){if(r!==null)return r.environmentBlendMode};function L(O){for(let X=0;X<O.removed.length;X++){const J=O.removed[X],ie=_.indexOf(J);ie>=0&&(_[ie]=null,x[ie].disconnect(J))}for(let X=0;X<O.added.length;X++){const J=O.added[X];let ie=_.indexOf(J);if(ie===-1){for(let pe=0;pe<x.length;pe++)if(pe>=_.length){_.push(J),ie=pe;break}else if(_[pe]===null){_[pe]=J,ie=pe;break}if(ie===-1)break}const te=x[ie];te&&te.connect(J)}}const k=new B,V=new B;function Z(O,X,J){k.setFromMatrixPosition(X.matrixWorld),V.setFromMatrixPosition(J.matrixWorld);const ie=k.distanceTo(V),te=X.projectionMatrix.elements,pe=J.projectionMatrix.elements,xe=te[14]/(te[10]-1),_e=te[14]/(te[10]+1),Ie=(te[9]+1)/te[5],j=(te[9]-1)/te[5],Oe=(te[8]-1)/te[0],Ee=(pe[8]+1)/pe[0],Le=xe*Oe,we=xe*Ee,it=ie/(-Oe+Ee),Ae=it*-Oe;X.matrixWorld.decompose(O.position,O.quaternion,O.scale),O.translateX(Ae),O.translateZ(it),O.matrixWorld.compose(O.position,O.quaternion,O.scale),O.matrixWorldInverse.copy(O.matrixWorld).invert();const R=xe+it,w=_e+it,$=Le-Ae,ae=we+(ie-Ae),se=Ie*_e/w*R,le=j*_e/w*R;O.projectionMatrix.makePerspective($,ae,se,le,R,w),O.projectionMatrixInverse.copy(O.projectionMatrix).invert()}function N(O,X){X===null?O.matrixWorld.copy(O.matrix):O.matrixWorld.multiplyMatrices(X.matrixWorld,O.matrix),O.matrixWorldInverse.copy(O.matrixWorld).invert()}this.updateCamera=function(O){if(r===null)return;M.near=y.near=E.near=O.near,M.far=y.far=E.far=O.far,(T!==M.near||H!==M.far)&&(r.updateRenderState({depthNear:M.near,depthFar:M.far}),T=M.near,H=M.far);const X=O.parent,J=M.cameras;N(M,X);for(let ie=0;ie<J.length;ie++)N(J[ie],X);J.length===2?Z(M,E,y):M.projectionMatrix.copy(E.projectionMatrix),z(O,M,X)};function z(O,X,J){J===null?O.matrix.copy(X.matrixWorld):(O.matrix.copy(J.matrixWorld),O.matrix.invert(),O.matrix.multiply(X.matrixWorld)),O.matrix.decompose(O.position,O.quaternion,O.scale),O.updateMatrixWorld(!0),O.projectionMatrix.copy(X.projectionMatrix),O.projectionMatrixInverse.copy(X.projectionMatrixInverse),O.isPerspectiveCamera&&(O.fov=Nh*2*Math.atan(1/O.projectionMatrix.elements[5]),O.zoom=1)}this.getCamera=function(){return M},this.getFoveation=function(){if(!(u===null&&p===null))return l},this.setFoveation=function(O){l=O,u!==null&&(u.fixedFoveation=O),p!==null&&p.fixedFoveation!==void 0&&(p.fixedFoveation=O)};let W=null;function ee(O,X){if(f=X.getViewerPose(c||o),v=X,f!==null){const J=f.views;p!==null&&(e.setRenderTargetFramebuffer(d,p.framebuffer),e.setRenderTarget(d));let ie=!1;J.length!==M.cameras.length&&(M.cameras.length=0,ie=!0);for(let te=0;te<J.length;te++){const pe=J[te];let xe=null;if(p!==null)xe=p.getViewport(pe);else{const Ie=h.getViewSubImage(u,pe);xe=Ie.viewport,te===0&&(e.setRenderTargetTextures(d,Ie.colorTexture,u.ignoreDepthValues?void 0:Ie.depthStencilTexture),e.setRenderTarget(d))}let _e=D[te];_e===void 0&&(_e=new Nn,_e.layers.enable(te),_e.viewport=new Dt,D[te]=_e),_e.matrix.fromArray(pe.transform.matrix),_e.matrix.decompose(_e.position,_e.quaternion,_e.scale),_e.projectionMatrix.fromArray(pe.projectionMatrix),_e.projectionMatrixInverse.copy(_e.projectionMatrix).invert(),_e.viewport.set(xe.x,xe.y,xe.width,xe.height),te===0&&(M.matrix.copy(_e.matrix),M.matrix.decompose(M.position,M.quaternion,M.scale)),ie===!0&&M.cameras.push(_e)}}for(let J=0;J<x.length;J++){const ie=_[J],te=x[J];ie!==null&&te!==void 0&&te.update(ie,X,c||o)}W&&W(O,X),X.detectedPlanes&&i.dispatchEvent({type:"planesdetected",data:X}),v=null}const ne=new vE;ne.setAnimationLoop(ee),this.setAnimationLoop=function(O){W=O},this.dispose=function(){}}}function jD(t,e){function n(m,d){m.matrixAutoUpdate===!0&&m.updateMatrix(),d.value.copy(m.matrix)}function i(m,d){d.color.getRGB(m.fogColor.value,pE(t)),d.isFog?(m.fogNear.value=d.near,m.fogFar.value=d.far):d.isFogExp2&&(m.fogDensity.value=d.density)}function r(m,d,x,_,S){d.isMeshBasicMaterial||d.isMeshLambertMaterial?s(m,d):d.isMeshToonMaterial?(s(m,d),h(m,d)):d.isMeshPhongMaterial?(s(m,d),f(m,d)):d.isMeshStandardMaterial?(s(m,d),u(m,d),d.isMeshPhysicalMaterial&&p(m,d,S)):d.isMeshMatcapMaterial?(s(m,d),v(m,d)):d.isMeshDepthMaterial?s(m,d):d.isMeshDistanceMaterial?(s(m,d),g(m,d)):d.isMeshNormalMaterial?s(m,d):d.isLineBasicMaterial?(o(m,d),d.isLineDashedMaterial&&a(m,d)):d.isPointsMaterial?l(m,d,x,_):d.isSpriteMaterial?c(m,d):d.isShadowMaterial?(m.color.value.copy(d.color),m.opacity.value=d.opacity):d.isShaderMaterial&&(d.uniformsNeedUpdate=!1)}function s(m,d){m.opacity.value=d.opacity,d.color&&m.diffuse.value.copy(d.color),d.emissive&&m.emissive.value.copy(d.emissive).multiplyScalar(d.emissiveIntensity),d.map&&(m.map.value=d.map,n(d.map,m.mapTransform)),d.alphaMap&&(m.alphaMap.value=d.alphaMap,n(d.alphaMap,m.alphaMapTransform)),d.bumpMap&&(m.bumpMap.value=d.bumpMap,n(d.bumpMap,m.bumpMapTransform),m.bumpScale.value=d.bumpScale,d.side===hn&&(m.bumpScale.value*=-1)),d.normalMap&&(m.normalMap.value=d.normalMap,n(d.normalMap,m.normalMapTransform),m.normalScale.value.copy(d.normalScale),d.side===hn&&m.normalScale.value.negate()),d.displacementMap&&(m.displacementMap.value=d.displacementMap,n(d.displacementMap,m.displacementMapTransform),m.displacementScale.value=d.displacementScale,m.displacementBias.value=d.displacementBias),d.emissiveMap&&(m.emissiveMap.value=d.emissiveMap,n(d.emissiveMap,m.emissiveMapTransform)),d.specularMap&&(m.specularMap.value=d.specularMap,n(d.specularMap,m.specularMapTransform)),d.alphaTest>0&&(m.alphaTest.value=d.alphaTest);const x=e.get(d).envMap;if(x&&(m.envMap.value=x,m.flipEnvMap.value=x.isCubeTexture&&x.isRenderTargetTexture===!1?-1:1,m.reflectivity.value=d.reflectivity,m.ior.value=d.ior,m.refractionRatio.value=d.refractionRatio),d.lightMap){m.lightMap.value=d.lightMap;const _=t._useLegacyLights===!0?Math.PI:1;m.lightMapIntensity.value=d.lightMapIntensity*_,n(d.lightMap,m.lightMapTransform)}d.aoMap&&(m.aoMap.value=d.aoMap,m.aoMapIntensity.value=d.aoMapIntensity,n(d.aoMap,m.aoMapTransform))}function o(m,d){m.diffuse.value.copy(d.color),m.opacity.value=d.opacity,d.map&&(m.map.value=d.map,n(d.map,m.mapTransform))}function a(m,d){m.dashSize.value=d.dashSize,m.totalSize.value=d.dashSize+d.gapSize,m.scale.value=d.scale}function l(m,d,x,_){m.diffuse.value.copy(d.color),m.opacity.value=d.opacity,m.size.value=d.size*x,m.scale.value=_*.5,d.map&&(m.map.value=d.map,n(d.map,m.uvTransform)),d.alphaMap&&(m.alphaMap.value=d.alphaMap,n(d.alphaMap,m.alphaMapTransform)),d.alphaTest>0&&(m.alphaTest.value=d.alphaTest)}function c(m,d){m.diffuse.value.copy(d.color),m.opacity.value=d.opacity,m.rotation.value=d.rotation,d.map&&(m.map.value=d.map,n(d.map,m.mapTransform)),d.alphaMap&&(m.alphaMap.value=d.alphaMap,n(d.alphaMap,m.alphaMapTransform)),d.alphaTest>0&&(m.alphaTest.value=d.alphaTest)}function f(m,d){m.specular.value.copy(d.specular),m.shininess.value=Math.max(d.shininess,1e-4)}function h(m,d){d.gradientMap&&(m.gradientMap.value=d.gradientMap)}function u(m,d){m.metalness.value=d.metalness,d.metalnessMap&&(m.metalnessMap.value=d.metalnessMap,n(d.metalnessMap,m.metalnessMapTransform)),m.roughness.value=d.roughness,d.roughnessMap&&(m.roughnessMap.value=d.roughnessMap,n(d.roughnessMap,m.roughnessMapTransform)),e.get(d).envMap&&(m.envMapIntensity.value=d.envMapIntensity)}function p(m,d,x){m.ior.value=d.ior,d.sheen>0&&(m.sheenColor.value.copy(d.sheenColor).multiplyScalar(d.sheen),m.sheenRoughness.value=d.sheenRoughness,d.sheenColorMap&&(m.sheenColorMap.value=d.sheenColorMap,n(d.sheenColorMap,m.sheenColorMapTransform)),d.sheenRoughnessMap&&(m.sheenRoughnessMap.value=d.sheenRoughnessMap,n(d.sheenRoughnessMap,m.sheenRoughnessMapTransform))),d.clearcoat>0&&(m.clearcoat.value=d.clearcoat,m.clearcoatRoughness.value=d.clearcoatRoughness,d.clearcoatMap&&(m.clearcoatMap.value=d.clearcoatMap,n(d.clearcoatMap,m.clearcoatMapTransform)),d.clearcoatRoughnessMap&&(m.clearcoatRoughnessMap.value=d.clearcoatRoughnessMap,n(d.clearcoatRoughnessMap,m.clearcoatRoughnessMapTransform)),d.clearcoatNormalMap&&(m.clearcoatNormalMap.value=d.clearcoatNormalMap,n(d.clearcoatNormalMap,m.clearcoatNormalMapTransform),m.clearcoatNormalScale.value.copy(d.clearcoatNormalScale),d.side===hn&&m.clearcoatNormalScale.value.negate())),d.iridescence>0&&(m.iridescence.value=d.iridescence,m.iridescenceIOR.value=d.iridescenceIOR,m.iridescenceThicknessMinimum.value=d.iridescenceThicknessRange[0],m.iridescenceThicknessMaximum.value=d.iridescenceThicknessRange[1],d.iridescenceMap&&(m.iridescenceMap.value=d.iridescenceMap,n(d.iridescenceMap,m.iridescenceMapTransform)),d.iridescenceThicknessMap&&(m.iridescenceThicknessMap.value=d.iridescenceThicknessMap,n(d.iridescenceThicknessMap,m.iridescenceThicknessMapTransform))),d.transmission>0&&(m.transmission.value=d.transmission,m.transmissionSamplerMap.value=x.texture,m.transmissionSamplerSize.value.set(x.width,x.height),d.transmissionMap&&(m.transmissionMap.value=d.transmissionMap,n(d.transmissionMap,m.transmissionMapTransform)),m.thickness.value=d.thickness,d.thicknessMap&&(m.thicknessMap.value=d.thicknessMap,n(d.thicknessMap,m.thicknessMapTransform)),m.attenuationDistance.value=d.attenuationDistance,m.attenuationColor.value.copy(d.attenuationColor)),d.anisotropy>0&&(m.anisotropyVector.value.set(d.anisotropy*Math.cos(d.anisotropyRotation),d.anisotropy*Math.sin(d.anisotropyRotation)),d.anisotropyMap&&(m.anisotropyMap.value=d.anisotropyMap,n(d.anisotropyMap,m.anisotropyMapTransform))),m.specularIntensity.value=d.specularIntensity,m.specularColor.value.copy(d.specularColor),d.specularColorMap&&(m.specularColorMap.value=d.specularColorMap,n(d.specularColorMap,m.specularColorMapTransform)),d.specularIntensityMap&&(m.specularIntensityMap.value=d.specularIntensityMap,n(d.specularIntensityMap,m.specularIntensityMapTransform))}function v(m,d){d.matcap&&(m.matcap.value=d.matcap)}function g(m,d){const x=e.get(d).light;m.referencePosition.value.setFromMatrixPosition(x.matrixWorld),m.nearDistance.value=x.shadow.camera.near,m.farDistance.value=x.shadow.camera.far}return{refreshFogUniforms:i,refreshMaterialUniforms:r}}function XD(t,e,n,i){let r={},s={},o=[];const a=n.isWebGL2?t.getParameter(t.MAX_UNIFORM_BUFFER_BINDINGS):0;function l(x,_){const S=_.program;i.uniformBlockBinding(x,S)}function c(x,_){let S=r[x.id];S===void 0&&(v(x),S=f(x),r[x.id]=S,x.addEventListener("dispose",m));const A=_.program;i.updateUBOMapping(x,A);const E=e.render.frame;s[x.id]!==E&&(u(x),s[x.id]=E)}function f(x){const _=h();x.__bindingPointIndex=_;const S=t.createBuffer(),A=x.__size,E=x.usage;return t.bindBuffer(t.UNIFORM_BUFFER,S),t.bufferData(t.UNIFORM_BUFFER,A,E),t.bindBuffer(t.UNIFORM_BUFFER,null),t.bindBufferBase(t.UNIFORM_BUFFER,_,S),S}function h(){for(let x=0;x<a;x++)if(o.indexOf(x)===-1)return o.push(x),x;return console.error("THREE.WebGLRenderer: Maximum number of simultaneously usable uniforms groups reached."),0}function u(x){const _=r[x.id],S=x.uniforms,A=x.__cache;t.bindBuffer(t.UNIFORM_BUFFER,_);for(let E=0,y=S.length;E<y;E++){const D=Array.isArray(S[E])?S[E]:[S[E]];for(let M=0,T=D.length;M<T;M++){const H=D[M];if(p(H,E,M,A)===!0){const F=H.__offset,Q=Array.isArray(H.value)?H.value:[H.value];let L=0;for(let k=0;k<Q.length;k++){const V=Q[k],Z=g(V);typeof V=="number"||typeof V=="boolean"?(H.__data[0]=V,t.bufferSubData(t.UNIFORM_BUFFER,F+L,H.__data)):V.isMatrix3?(H.__data[0]=V.elements[0],H.__data[1]=V.elements[1],H.__data[2]=V.elements[2],H.__data[3]=0,H.__data[4]=V.elements[3],H.__data[5]=V.elements[4],H.__data[6]=V.elements[5],H.__data[7]=0,H.__data[8]=V.elements[6],H.__data[9]=V.elements[7],H.__data[10]=V.elements[8],H.__data[11]=0):(V.toArray(H.__data,L),L+=Z.storage/Float32Array.BYTES_PER_ELEMENT)}t.bufferSubData(t.UNIFORM_BUFFER,F,H.__data)}}}t.bindBuffer(t.UNIFORM_BUFFER,null)}function p(x,_,S,A){const E=x.value,y=_+"_"+S;if(A[y]===void 0)return typeof E=="number"||typeof E=="boolean"?A[y]=E:A[y]=E.clone(),!0;{const D=A[y];if(typeof E=="number"||typeof E=="boolean"){if(D!==E)return A[y]=E,!0}else if(D.equals(E)===!1)return D.copy(E),!0}return!1}function v(x){const _=x.uniforms;let S=0;const A=16;for(let y=0,D=_.length;y<D;y++){const M=Array.isArray(_[y])?_[y]:[_[y]];for(let T=0,H=M.length;T<H;T++){const F=M[T],Q=Array.isArray(F.value)?F.value:[F.value];for(let L=0,k=Q.length;L<k;L++){const V=Q[L],Z=g(V),N=S%A;N!==0&&A-N<Z.boundary&&(S+=A-N),F.__data=new Float32Array(Z.storage/Float32Array.BYTES_PER_ELEMENT),F.__offset=S,S+=Z.storage}}}const E=S%A;return E>0&&(S+=A-E),x.__size=S,x.__cache={},this}function g(x){const _={boundary:0,storage:0};return typeof x=="number"||typeof x=="boolean"?(_.boundary=4,_.storage=4):x.isVector2?(_.boundary=8,_.storage=8):x.isVector3||x.isColor?(_.boundary=16,_.storage=12):x.isVector4?(_.boundary=16,_.storage=16):x.isMatrix3?(_.boundary=48,_.storage=48):x.isMatrix4?(_.boundary=64,_.storage=64):x.isTexture?console.warn("THREE.WebGLRenderer: Texture samplers can not be part of an uniforms group."):console.warn("THREE.WebGLRenderer: Unsupported uniform value type.",x),_}function m(x){const _=x.target;_.removeEventListener("dispose",m);const S=o.indexOf(_.__bindingPointIndex);o.splice(S,1),t.deleteBuffer(r[_.id]),delete r[_.id],delete s[_.id]}function d(){for(const x in r)t.deleteBuffer(r[x]);o=[],r={},s={}}return{bind:l,update:c,dispose:d}}class TE{constructor(e={}){const{canvas:n=GR(),context:i=null,depth:r=!0,stencil:s=!0,alpha:o=!1,antialias:a=!1,premultipliedAlpha:l=!0,preserveDrawingBuffer:c=!1,powerPreference:f="default",failIfMajorPerformanceCaveat:h=!1}=e;this.isWebGLRenderer=!0;let u;i!==null?u=i.getContextAttributes().alpha:u=o;const p=new Uint32Array(4),v=new Int32Array(4);let g=null,m=null;const d=[],x=[];this.domElement=n,this.debug={checkShaderErrors:!0,onShaderError:null},this.autoClear=!0,this.autoClearColor=!0,this.autoClearDepth=!0,this.autoClearStencil=!0,this.sortObjects=!0,this.clippingPlanes=[],this.localClippingEnabled=!1,this._outputColorSpace=Nt,this._useLegacyLights=!1,this.toneMapping=Sr,this.toneMappingExposure=1;const _=this;let S=!1,A=0,E=0,y=null,D=-1,M=null;const T=new Dt,H=new Dt;let F=null;const Q=new Ke(0);let L=0,k=n.width,V=n.height,Z=1,N=null,z=null;const W=new Dt(0,0,k,V),ee=new Dt(0,0,k,V);let ne=!1;const O=new om;let X=!1,J=!1,ie=null;const te=new Mt,pe=new ze,xe=new B,_e={background:null,fog:null,environment:null,overrideMaterial:null,isScene:!0};function Ie(){return y===null?Z:1}let j=i;function Oe(b,G){for(let q=0;q<b.length;q++){const K=b[q],Y=n.getContext(K,G);if(Y!==null)return Y}return null}try{const b={alpha:!0,depth:r,stencil:s,antialias:a,premultipliedAlpha:l,preserveDrawingBuffer:c,powerPreference:f,failIfMajorPerformanceCaveat:h};if("setAttribute"in n&&n.setAttribute("data-engine",`three.js r${nm}`),n.addEventListener("webglcontextlost",he,!1),n.addEventListener("webglcontextrestored",U,!1),n.addEventListener("webglcontextcreationerror",fe,!1),j===null){const G=["webgl2","webgl","experimental-webgl"];if(_.isWebGL1Renderer===!0&&G.shift(),j=Oe(G,b),j===null)throw Oe(G)?new Error("Error creating WebGL context with your selected attributes."):new Error("Error creating WebGL context.")}typeof WebGLRenderingContext<"u"&&j instanceof WebGLRenderingContext&&console.warn("THREE.WebGLRenderer: WebGL 1 support was deprecated in r153 and will be removed in r163."),j.getShaderPrecisionFormat===void 0&&(j.getShaderPrecisionFormat=function(){return{rangeMin:1,rangeMax:1,precision:1}})}catch(b){throw console.error("THREE.WebGLRenderer: "+b.message),b}let Ee,Le,we,it,Ae,R,w,$,ae,se,le,be,ve,Me,De,Be,oe,Ze,P,re,me,ue,Ce,Xe;function Qe(){Ee=new nN(j),Le=new K2(j,Ee,e),Ee.init(Le),ue=new HD(j,Ee,Le),we=new zD(j,Ee,Le),it=new sN(j),Ae=new TD,R=new BD(j,Ee,we,Ae,Le,ue,it),w=new Q2(_),$=new tN(_),ae=new hP(j,Le),Ce=new Y2(j,Ee,ae,Le),se=new iN(j,ae,it,Ce),le=new cN(j,se,ae,it),P=new lN(j,Le,R),Be=new Z2(Ae),be=new wD(_,w,$,Ee,Le,Ce,Be),ve=new jD(_,Ae),Me=new bD,De=new DD(Ee,Le),Ze=new $2(_,w,$,we,le,u,l),oe=new kD(_,le,Le),Xe=new XD(j,it,Le,we),re=new q2(j,Ee,it,Le),me=new rN(j,Ee,it,Le),it.programs=be.programs,_.capabilities=Le,_.extensions=Ee,_.properties=Ae,_.renderLists=Me,_.shadowMap=oe,_.state=we,_.info=it}Qe();const We=new WD(_,j);this.xr=We,this.getContext=function(){return j},this.getContextAttributes=function(){return j.getContextAttributes()},this.forceContextLoss=function(){const b=Ee.get("WEBGL_lose_context");b&&b.loseContext()},this.forceContextRestore=function(){const b=Ee.get("WEBGL_lose_context");b&&b.restoreContext()},this.getPixelRatio=function(){return Z},this.setPixelRatio=function(b){b!==void 0&&(Z=b,this.setSize(k,V,!1))},this.getSize=function(b){return b.set(k,V)},this.setSize=function(b,G,q=!0){if(We.isPresenting){console.warn("THREE.WebGLRenderer: Can't change size while VR device is presenting.");return}k=b,V=G,n.width=Math.floor(b*Z),n.height=Math.floor(G*Z),q===!0&&(n.style.width=b+"px",n.style.height=G+"px"),this.setViewport(0,0,b,G)},this.getDrawingBufferSize=function(b){return b.set(k*Z,V*Z).floor()},this.setDrawingBufferSize=function(b,G,q){k=b,V=G,Z=q,n.width=Math.floor(b*q),n.height=Math.floor(G*q),this.setViewport(0,0,b,G)},this.getCurrentViewport=function(b){return b.copy(T)},this.getViewport=function(b){return b.copy(W)},this.setViewport=function(b,G,q,K){b.isVector4?W.set(b.x,b.y,b.z,b.w):W.set(b,G,q,K),we.viewport(T.copy(W).multiplyScalar(Z).floor())},this.getScissor=function(b){return b.copy(ee)},this.setScissor=function(b,G,q,K){b.isVector4?ee.set(b.x,b.y,b.z,b.w):ee.set(b,G,q,K),we.scissor(H.copy(ee).multiplyScalar(Z).floor())},this.getScissorTest=function(){return ne},this.setScissorTest=function(b){we.setScissorTest(ne=b)},this.setOpaqueSort=function(b){N=b},this.setTransparentSort=function(b){z=b},this.getClearColor=function(b){return b.copy(Ze.getClearColor())},this.setClearColor=function(){Ze.setClearColor.apply(Ze,arguments)},this.getClearAlpha=function(){return Ze.getClearAlpha()},this.setClearAlpha=function(){Ze.setClearAlpha.apply(Ze,arguments)},this.clear=function(b=!0,G=!0,q=!0){let K=0;if(b){let Y=!1;if(y!==null){const ye=y.texture.format;Y=ye===eE||ye===JS||ye===QS}if(Y){const ye=y.texture.type,Pe=ye===Er||ye===lr||ye===im||ye===os||ye===KS||ye===ZS,Ue=Ze.getClearColor(),Fe=Ze.getClearAlpha(),je=Ue.r,ke=Ue.g,He=Ue.b;Pe?(p[0]=je,p[1]=ke,p[2]=He,p[3]=Fe,j.clearBufferuiv(j.COLOR,0,p)):(v[0]=je,v[1]=ke,v[2]=He,v[3]=Fe,j.clearBufferiv(j.COLOR,0,v))}else K|=j.COLOR_BUFFER_BIT}G&&(K|=j.DEPTH_BUFFER_BIT),q&&(K|=j.STENCIL_BUFFER_BIT,this.state.buffers.stencil.setMask(4294967295)),j.clear(K)},this.clearColor=function(){this.clear(!0,!1,!1)},this.clearDepth=function(){this.clear(!1,!0,!1)},this.clearStencil=function(){this.clear(!1,!1,!0)},this.dispose=function(){n.removeEventListener("webglcontextlost",he,!1),n.removeEventListener("webglcontextrestored",U,!1),n.removeEventListener("webglcontextcreationerror",fe,!1),Me.dispose(),De.dispose(),Ae.dispose(),w.dispose(),$.dispose(),le.dispose(),Ce.dispose(),Xe.dispose(),be.dispose(),We.dispose(),We.removeEventListener("sessionstart",Xt),We.removeEventListener("sessionend",ot),ie&&(ie.dispose(),ie=null),$t.stop()};function he(b){b.preventDefault(),console.log("THREE.WebGLRenderer: Context Lost."),S=!0}function U(){console.log("THREE.WebGLRenderer: Context Restored."),S=!1;const b=it.autoReset,G=oe.enabled,q=oe.autoUpdate,K=oe.needsUpdate,Y=oe.type;Qe(),it.autoReset=b,oe.enabled=G,oe.autoUpdate=q,oe.needsUpdate=K,oe.type=Y}function fe(b){console.error("THREE.WebGLRenderer: A WebGL context could not be created. Reason: ",b.statusMessage)}function de(b){const G=b.target;G.removeEventListener("dispose",de),Ne(G)}function Ne(b){Re(b),Ae.remove(b)}function Re(b){const G=Ae.get(b).programs;G!==void 0&&(G.forEach(function(q){be.releaseProgram(q)}),b.isShaderMaterial&&be.releaseShaderCache(b))}this.renderBufferDirect=function(b,G,q,K,Y,ye){G===null&&(G=_e);const Pe=Y.isMesh&&Y.matrixWorld.determinant()<0,Ue=RE(b,G,q,K,Y);we.setMaterial(K,Pe);let Fe=q.index,je=1;if(K.wireframe===!0){if(Fe=se.getWireframeAttribute(q),Fe===void 0)return;je=2}const ke=q.drawRange,He=q.attributes.position;let xt=ke.start*je,pn=(ke.start+ke.count)*je;ye!==null&&(xt=Math.max(xt,ye.start*je),pn=Math.min(pn,(ye.start+ye.count)*je)),Fe!==null?(xt=Math.max(xt,0),pn=Math.min(pn,Fe.count)):He!=null&&(xt=Math.max(xt,0),pn=Math.min(pn,He.count));const Rt=pn-xt;if(Rt<0||Rt===1/0)return;Ce.setup(Y,K,Ue,q,Fe);let pi,dt=re;if(Fe!==null&&(pi=ae.get(Fe),dt=me,dt.setIndex(pi)),Y.isMesh)K.wireframe===!0?(we.setLineWidth(K.wireframeLinewidth*Ie()),dt.setMode(j.LINES)):dt.setMode(j.TRIANGLES);else if(Y.isLine){let $e=K.linewidth;$e===void 0&&($e=1),we.setLineWidth($e*Ie()),Y.isLineSegments?dt.setMode(j.LINES):Y.isLineLoop?dt.setMode(j.LINE_LOOP):dt.setMode(j.LINE_STRIP)}else Y.isPoints?dt.setMode(j.POINTS):Y.isSprite&&dt.setMode(j.TRIANGLES);if(Y.isBatchedMesh)dt.renderMultiDraw(Y._multiDrawStarts,Y._multiDrawCounts,Y._multiDrawCount);else if(Y.isInstancedMesh)dt.renderInstances(xt,Rt,Y.count);else if(q.isInstancedBufferGeometry){const $e=q._maxInstanceCount!==void 0?q._maxInstanceCount:1/0,ju=Math.min(q.instanceCount,$e);dt.renderInstances(xt,Rt,ju)}else dt.render(xt,Rt)};function et(b,G,q){b.transparent===!0&&b.side===Ai&&b.forceSinglePass===!1?(b.side=hn,b.needsUpdate=!0,cl(b,G,q),b.side=Cr,b.needsUpdate=!0,cl(b,G,q),b.side=Ai):cl(b,G,q)}this.compile=function(b,G,q=null){q===null&&(q=b),m=De.get(q),m.init(),x.push(m),q.traverseVisible(function(Y){Y.isLight&&Y.layers.test(G.layers)&&(m.pushLight(Y),Y.castShadow&&m.pushShadow(Y))}),b!==q&&b.traverseVisible(function(Y){Y.isLight&&Y.layers.test(G.layers)&&(m.pushLight(Y),Y.castShadow&&m.pushShadow(Y))}),m.setupLights(_._useLegacyLights);const K=new Set;return b.traverse(function(Y){const ye=Y.material;if(ye)if(Array.isArray(ye))for(let Pe=0;Pe<ye.length;Pe++){const Ue=ye[Pe];et(Ue,q,Y),K.add(Ue)}else et(ye,q,Y),K.add(ye)}),x.pop(),m=null,K},this.compileAsync=function(b,G,q=null){const K=this.compile(b,G,q);return new Promise(Y=>{function ye(){if(K.forEach(function(Pe){Ae.get(Pe).currentProgram.isReady()&&K.delete(Pe)}),K.size===0){Y(b);return}setTimeout(ye,10)}Ee.get("KHR_parallel_shader_compile")!==null?ye():setTimeout(ye,10)})};let tt=null;function Ct(b){tt&&tt(b)}function Xt(){$t.stop()}function ot(){$t.start()}const $t=new vE;$t.setAnimationLoop(Ct),typeof self<"u"&&$t.setContext(self),this.setAnimationLoop=function(b){tt=b,We.setAnimationLoop(b),b===null?$t.stop():$t.start()},We.addEventListener("sessionstart",Xt),We.addEventListener("sessionend",ot),this.render=function(b,G){if(G!==void 0&&G.isCamera!==!0){console.error("THREE.WebGLRenderer.render: camera is not an instance of THREE.Camera.");return}if(S===!0)return;b.matrixWorldAutoUpdate===!0&&b.updateMatrixWorld(),G.parent===null&&G.matrixWorldAutoUpdate===!0&&G.updateMatrixWorld(),We.enabled===!0&&We.isPresenting===!0&&(We.cameraAutoUpdate===!0&&We.updateCamera(G),G=We.getCamera()),b.isScene===!0&&b.onBeforeRender(_,b,G,y),m=De.get(b,x.length),m.init(),x.push(m),te.multiplyMatrices(G.projectionMatrix,G.matrixWorldInverse),O.setFromProjectionMatrix(te),J=this.localClippingEnabled,X=Be.init(this.clippingPlanes,J),g=Me.get(b,d.length),g.init(),d.push(g),ti(b,G,0,_.sortObjects),g.finish(),_.sortObjects===!0&&g.sort(N,z),this.info.render.frame++,X===!0&&Be.beginShadows();const q=m.state.shadowsArray;if(oe.render(q,b,G),X===!0&&Be.endShadows(),this.info.autoReset===!0&&this.info.reset(),Ze.render(g,b),m.setupLights(_._useLegacyLights),G.isArrayCamera){const K=G.cameras;for(let Y=0,ye=K.length;Y<ye;Y++){const Pe=K[Y];fm(g,b,Pe,Pe.viewport)}}else fm(g,b,G);y!==null&&(R.updateMultisampleRenderTarget(y),R.updateRenderTargetMipmap(y)),b.isScene===!0&&b.onAfterRender(_,b,G),Ce.resetDefaultState(),D=-1,M=null,x.pop(),x.length>0?m=x[x.length-1]:m=null,d.pop(),d.length>0?g=d[d.length-1]:g=null};function ti(b,G,q,K){if(b.visible===!1)return;if(b.layers.test(G.layers)){if(b.isGroup)q=b.renderOrder;else if(b.isLOD)b.autoUpdate===!0&&b.update(G);else if(b.isLight)m.pushLight(b),b.castShadow&&m.pushShadow(b);else if(b.isSprite){if(!b.frustumCulled||O.intersectsSprite(b)){K&&xe.setFromMatrixPosition(b.matrixWorld).applyMatrix4(te);const Pe=le.update(b),Ue=b.material;Ue.visible&&g.push(b,Pe,Ue,q,xe.z,null)}}else if((b.isMesh||b.isLine||b.isPoints)&&(!b.frustumCulled||O.intersectsObject(b))){const Pe=le.update(b),Ue=b.material;if(K&&(b.boundingSphere!==void 0?(b.boundingSphere===null&&b.computeBoundingSphere(),xe.copy(b.boundingSphere.center)):(Pe.boundingSphere===null&&Pe.computeBoundingSphere(),xe.copy(Pe.boundingSphere.center)),xe.applyMatrix4(b.matrixWorld).applyMatrix4(te)),Array.isArray(Ue)){const Fe=Pe.groups;for(let je=0,ke=Fe.length;je<ke;je++){const He=Fe[je],xt=Ue[He.materialIndex];xt&&xt.visible&&g.push(b,Pe,xt,q,xe.z,He)}}else Ue.visible&&g.push(b,Pe,Ue,q,xe.z,null)}}const ye=b.children;for(let Pe=0,Ue=ye.length;Pe<Ue;Pe++)ti(ye[Pe],G,q,K)}function fm(b,G,q,K){const Y=b.opaque,ye=b.transmissive,Pe=b.transparent;m.setupLightsView(q),X===!0&&Be.setGlobalState(_.clippingPlanes,q),ye.length>0&&CE(Y,ye,G,q),K&&we.viewport(T.copy(K)),Y.length>0&&ll(Y,G,q),ye.length>0&&ll(ye,G,q),Pe.length>0&&ll(Pe,G,q),we.buffers.depth.setTest(!0),we.buffers.depth.setMask(!0),we.buffers.color.setMask(!0),we.setPolygonOffset(!1)}function CE(b,G,q,K){if((q.isScene===!0?q.overrideMaterial:null)!==null)return;const ye=Le.isWebGL2;ie===null&&(ie=new _s(1,1,{generateMipmaps:!0,type:Ee.has("EXT_color_buffer_half_float")?Ka:Er,minFilter:qa,samples:ye?4:0})),_.getDrawingBufferSize(pe),ye?ie.setSize(pe.x,pe.y):ie.setSize(Dh(pe.x),Dh(pe.y));const Pe=_.getRenderTarget();_.setRenderTarget(ie),_.getClearColor(Q),L=_.getClearAlpha(),L<1&&_.setClearColor(16777215,.5),_.clear();const Ue=_.toneMapping;_.toneMapping=Sr,ll(b,q,K),R.updateMultisampleRenderTarget(ie),R.updateRenderTargetMipmap(ie);let Fe=!1;for(let je=0,ke=G.length;je<ke;je++){const He=G[je],xt=He.object,pn=He.geometry,Rt=He.material,pi=He.group;if(Rt.side===Ai&&xt.layers.test(K.layers)){const dt=Rt.side;Rt.side=hn,Rt.needsUpdate=!0,dm(xt,q,K,pn,Rt,pi),Rt.side=dt,Rt.needsUpdate=!0,Fe=!0}}Fe===!0&&(R.updateMultisampleRenderTarget(ie),R.updateRenderTargetMipmap(ie)),_.setRenderTarget(Pe),_.setClearColor(Q,L),_.toneMapping=Ue}function ll(b,G,q){const K=G.isScene===!0?G.overrideMaterial:null;for(let Y=0,ye=b.length;Y<ye;Y++){const Pe=b[Y],Ue=Pe.object,Fe=Pe.geometry,je=K===null?Pe.material:K,ke=Pe.group;Ue.layers.test(q.layers)&&dm(Ue,G,q,Fe,je,ke)}}function dm(b,G,q,K,Y,ye){b.onBeforeRender(_,G,q,K,Y,ye),b.modelViewMatrix.multiplyMatrices(q.matrixWorldInverse,b.matrixWorld),b.normalMatrix.getNormalMatrix(b.modelViewMatrix),Y.onBeforeRender(_,G,q,K,b,ye),Y.transparent===!0&&Y.side===Ai&&Y.forceSinglePass===!1?(Y.side=hn,Y.needsUpdate=!0,_.renderBufferDirect(q,G,K,Y,b,ye),Y.side=Cr,Y.needsUpdate=!0,_.renderBufferDirect(q,G,K,Y,b,ye),Y.side=Ai):_.renderBufferDirect(q,G,K,Y,b,ye),b.onAfterRender(_,G,q,K,Y,ye)}function cl(b,G,q){G.isScene!==!0&&(G=_e);const K=Ae.get(b),Y=m.state.lights,ye=m.state.shadowsArray,Pe=Y.state.version,Ue=be.getParameters(b,Y.state,ye,G,q),Fe=be.getProgramCacheKey(Ue);let je=K.programs;K.environment=b.isMeshStandardMaterial?G.environment:null,K.fog=G.fog,K.envMap=(b.isMeshStandardMaterial?$:w).get(b.envMap||K.environment),je===void 0&&(b.addEventListener("dispose",de),je=new Map,K.programs=je);let ke=je.get(Fe);if(ke!==void 0){if(K.currentProgram===ke&&K.lightsStateVersion===Pe)return pm(b,Ue),ke}else Ue.uniforms=be.getUniforms(b),b.onBuild(q,Ue,_),b.onBeforeCompile(Ue,_),ke=be.acquireProgram(Ue,Fe),je.set(Fe,ke),K.uniforms=Ue.uniforms;const He=K.uniforms;return(!b.isShaderMaterial&&!b.isRawShaderMaterial||b.clipping===!0)&&(He.clippingPlanes=Be.uniform),pm(b,Ue),K.needsLights=LE(b),K.lightsStateVersion=Pe,K.needsLights&&(He.ambientLightColor.value=Y.state.ambient,He.lightProbe.value=Y.state.probe,He.directionalLights.value=Y.state.directional,He.directionalLightShadows.value=Y.state.directionalShadow,He.spotLights.value=Y.state.spot,He.spotLightShadows.value=Y.state.spotShadow,He.rectAreaLights.value=Y.state.rectArea,He.ltc_1.value=Y.state.rectAreaLTC1,He.ltc_2.value=Y.state.rectAreaLTC2,He.pointLights.value=Y.state.point,He.pointLightShadows.value=Y.state.pointShadow,He.hemisphereLights.value=Y.state.hemi,He.directionalShadowMap.value=Y.state.directionalShadowMap,He.directionalShadowMatrix.value=Y.state.directionalShadowMatrix,He.spotShadowMap.value=Y.state.spotShadowMap,He.spotLightMatrix.value=Y.state.spotLightMatrix,He.spotLightMap.value=Y.state.spotLightMap,He.pointShadowMap.value=Y.state.pointShadowMap,He.pointShadowMatrix.value=Y.state.pointShadowMatrix),K.currentProgram=ke,K.uniformsList=null,ke}function hm(b){if(b.uniformsList===null){const G=b.currentProgram.getUniforms();b.uniformsList=wc.seqWithValue(G.seq,b.uniforms)}return b.uniformsList}function pm(b,G){const q=Ae.get(b);q.outputColorSpace=G.outputColorSpace,q.batching=G.batching,q.instancing=G.instancing,q.instancingColor=G.instancingColor,q.skinning=G.skinning,q.morphTargets=G.morphTargets,q.morphNormals=G.morphNormals,q.morphColors=G.morphColors,q.morphTargetsCount=G.morphTargetsCount,q.numClippingPlanes=G.numClippingPlanes,q.numIntersection=G.numClipIntersection,q.vertexAlphas=G.vertexAlphas,q.vertexTangents=G.vertexTangents,q.toneMapping=G.toneMapping}function RE(b,G,q,K,Y){G.isScene!==!0&&(G=_e),R.resetTextureUnits();const ye=G.fog,Pe=K.isMeshStandardMaterial?G.environment:null,Ue=y===null?_.outputColorSpace:y.isXRRenderTarget===!0?y.texture.colorSpace:Bi,Fe=(K.isMeshStandardMaterial?$:w).get(K.envMap||Pe),je=K.vertexColors===!0&&!!q.attributes.color&&q.attributes.color.itemSize===4,ke=!!q.attributes.tangent&&(!!K.normalMap||K.anisotropy>0),He=!!q.morphAttributes.position,xt=!!q.morphAttributes.normal,pn=!!q.morphAttributes.color;let Rt=Sr;K.toneMapped&&(y===null||y.isXRRenderTarget===!0)&&(Rt=_.toneMapping);const pi=q.morphAttributes.position||q.morphAttributes.normal||q.morphAttributes.color,dt=pi!==void 0?pi.length:0,$e=Ae.get(K),ju=m.state.lights;if(X===!0&&(J===!0||b!==M)){const An=b===M&&K.id===D;Be.setState(K,b,An)}let vt=!1;K.version===$e.__version?($e.needsLights&&$e.lightsStateVersion!==ju.state.version||$e.outputColorSpace!==Ue||Y.isBatchedMesh&&$e.batching===!1||!Y.isBatchedMesh&&$e.batching===!0||Y.isInstancedMesh&&$e.instancing===!1||!Y.isInstancedMesh&&$e.instancing===!0||Y.isSkinnedMesh&&$e.skinning===!1||!Y.isSkinnedMesh&&$e.skinning===!0||Y.isInstancedMesh&&$e.instancingColor===!0&&Y.instanceColor===null||Y.isInstancedMesh&&$e.instancingColor===!1&&Y.instanceColor!==null||$e.envMap!==Fe||K.fog===!0&&$e.fog!==ye||$e.numClippingPlanes!==void 0&&($e.numClippingPlanes!==Be.numPlanes||$e.numIntersection!==Be.numIntersection)||$e.vertexAlphas!==je||$e.vertexTangents!==ke||$e.morphTargets!==He||$e.morphNormals!==xt||$e.morphColors!==pn||$e.toneMapping!==Rt||Le.isWebGL2===!0&&$e.morphTargetsCount!==dt)&&(vt=!0):(vt=!0,$e.__version=K.version);let Fr=$e.currentProgram;vt===!0&&(Fr=cl(K,G,Y));let mm=!1,Wo=!1,Xu=!1;const zt=Fr.getUniforms(),kr=$e.uniforms;if(we.useProgram(Fr.program)&&(mm=!0,Wo=!0,Xu=!0),K.id!==D&&(D=K.id,Wo=!0),mm||M!==b){zt.setValue(j,"projectionMatrix",b.projectionMatrix),zt.setValue(j,"viewMatrix",b.matrixWorldInverse);const An=zt.map.cameraPosition;An!==void 0&&An.setValue(j,xe.setFromMatrixPosition(b.matrixWorld)),Le.logarithmicDepthBuffer&&zt.setValue(j,"logDepthBufFC",2/(Math.log(b.far+1)/Math.LN2)),(K.isMeshPhongMaterial||K.isMeshToonMaterial||K.isMeshLambertMaterial||K.isMeshBasicMaterial||K.isMeshStandardMaterial||K.isShaderMaterial)&&zt.setValue(j,"isOrthographic",b.isOrthographicCamera===!0),M!==b&&(M=b,Wo=!0,Xu=!0)}if(Y.isSkinnedMesh){zt.setOptional(j,Y,"bindMatrix"),zt.setOptional(j,Y,"bindMatrixInverse");const An=Y.skeleton;An&&(Le.floatVertexTextures?(An.boneTexture===null&&An.computeBoneTexture(),zt.setValue(j,"boneTexture",An.boneTexture,R)):console.warn("THREE.WebGLRenderer: SkinnedMesh can only be used with WebGL 2. With WebGL 1 OES_texture_float and vertex textures support is required."))}Y.isBatchedMesh&&(zt.setOptional(j,Y,"batchingTexture"),zt.setValue(j,"batchingTexture",Y._matricesTexture,R));const $u=q.morphAttributes;if(($u.position!==void 0||$u.normal!==void 0||$u.color!==void 0&&Le.isWebGL2===!0)&&P.update(Y,q,Fr),(Wo||$e.receiveShadow!==Y.receiveShadow)&&($e.receiveShadow=Y.receiveShadow,zt.setValue(j,"receiveShadow",Y.receiveShadow)),K.isMeshGouraudMaterial&&K.envMap!==null&&(kr.envMap.value=Fe,kr.flipEnvMap.value=Fe.isCubeTexture&&Fe.isRenderTargetTexture===!1?-1:1),Wo&&(zt.setValue(j,"toneMappingExposure",_.toneMappingExposure),$e.needsLights&&PE(kr,Xu),ye&&K.fog===!0&&ve.refreshFogUniforms(kr,ye),ve.refreshMaterialUniforms(kr,K,Z,V,ie),wc.upload(j,hm($e),kr,R)),K.isShaderMaterial&&K.uniformsNeedUpdate===!0&&(wc.upload(j,hm($e),kr,R),K.uniformsNeedUpdate=!1),K.isSpriteMaterial&&zt.setValue(j,"center",Y.center),zt.setValue(j,"modelViewMatrix",Y.modelViewMatrix),zt.setValue(j,"normalMatrix",Y.normalMatrix),zt.setValue(j,"modelMatrix",Y.matrixWorld),K.isShaderMaterial||K.isRawShaderMaterial){const An=K.uniformsGroups;for(let Yu=0,NE=An.length;Yu<NE;Yu++)if(Le.isWebGL2){const gm=An[Yu];Xe.update(gm,Fr),Xe.bind(gm,Fr)}else console.warn("THREE.WebGLRenderer: Uniform Buffer Objects can only be used with WebGL 2.")}return Fr}function PE(b,G){b.ambientLightColor.needsUpdate=G,b.lightProbe.needsUpdate=G,b.directionalLights.needsUpdate=G,b.directionalLightShadows.needsUpdate=G,b.pointLights.needsUpdate=G,b.pointLightShadows.needsUpdate=G,b.spotLights.needsUpdate=G,b.spotLightShadows.needsUpdate=G,b.rectAreaLights.needsUpdate=G,b.hemisphereLights.needsUpdate=G}function LE(b){return b.isMeshLambertMaterial||b.isMeshToonMaterial||b.isMeshPhongMaterial||b.isMeshStandardMaterial||b.isShadowMaterial||b.isShaderMaterial&&b.lights===!0}this.getActiveCubeFace=function(){return A},this.getActiveMipmapLevel=function(){return E},this.getRenderTarget=function(){return y},this.setRenderTargetTextures=function(b,G,q){Ae.get(b.texture).__webglTexture=G,Ae.get(b.depthTexture).__webglTexture=q;const K=Ae.get(b);K.__hasExternalTextures=!0,K.__hasExternalTextures&&(K.__autoAllocateDepthBuffer=q===void 0,K.__autoAllocateDepthBuffer||Ee.has("WEBGL_multisampled_render_to_texture")===!0&&(console.warn("THREE.WebGLRenderer: Render-to-texture extension was disabled because an external texture was provided"),K.__useRenderToTexture=!1))},this.setRenderTargetFramebuffer=function(b,G){const q=Ae.get(b);q.__webglFramebuffer=G,q.__useDefaultFramebuffer=G===void 0},this.setRenderTarget=function(b,G=0,q=0){y=b,A=G,E=q;let K=!0,Y=null,ye=!1,Pe=!1;if(b){const Fe=Ae.get(b);Fe.__useDefaultFramebuffer!==void 0?(we.bindFramebuffer(j.FRAMEBUFFER,null),K=!1):Fe.__webglFramebuffer===void 0?R.setupRenderTarget(b):Fe.__hasExternalTextures&&R.rebindTextures(b,Ae.get(b.texture).__webglTexture,Ae.get(b.depthTexture).__webglTexture);const je=b.texture;(je.isData3DTexture||je.isDataArrayTexture||je.isCompressedArrayTexture)&&(Pe=!0);const ke=Ae.get(b).__webglFramebuffer;b.isWebGLCubeRenderTarget?(Array.isArray(ke[G])?Y=ke[G][q]:Y=ke[G],ye=!0):Le.isWebGL2&&b.samples>0&&R.useMultisampledRTT(b)===!1?Y=Ae.get(b).__webglMultisampledFramebuffer:Array.isArray(ke)?Y=ke[q]:Y=ke,T.copy(b.viewport),H.copy(b.scissor),F=b.scissorTest}else T.copy(W).multiplyScalar(Z).floor(),H.copy(ee).multiplyScalar(Z).floor(),F=ne;if(we.bindFramebuffer(j.FRAMEBUFFER,Y)&&Le.drawBuffers&&K&&we.drawBuffers(b,Y),we.viewport(T),we.scissor(H),we.setScissorTest(F),ye){const Fe=Ae.get(b.texture);j.framebufferTexture2D(j.FRAMEBUFFER,j.COLOR_ATTACHMENT0,j.TEXTURE_CUBE_MAP_POSITIVE_X+G,Fe.__webglTexture,q)}else if(Pe){const Fe=Ae.get(b.texture),je=G||0;j.framebufferTextureLayer(j.FRAMEBUFFER,j.COLOR_ATTACHMENT0,Fe.__webglTexture,q||0,je)}D=-1},this.readRenderTargetPixels=function(b,G,q,K,Y,ye,Pe){if(!(b&&b.isWebGLRenderTarget)){console.error("THREE.WebGLRenderer.readRenderTargetPixels: renderTarget is not THREE.WebGLRenderTarget.");return}let Ue=Ae.get(b).__webglFramebuffer;if(b.isWebGLCubeRenderTarget&&Pe!==void 0&&(Ue=Ue[Pe]),Ue){we.bindFramebuffer(j.FRAMEBUFFER,Ue);try{const Fe=b.texture,je=Fe.format,ke=Fe.type;if(je!==$n&&ue.convert(je)!==j.getParameter(j.IMPLEMENTATION_COLOR_READ_FORMAT)){console.error("THREE.WebGLRenderer.readRenderTargetPixels: renderTarget is not in RGBA or implementation defined format.");return}const He=ke===Ka&&(Ee.has("EXT_color_buffer_half_float")||Le.isWebGL2&&Ee.has("EXT_color_buffer_float"));if(ke!==Er&&ue.convert(ke)!==j.getParameter(j.IMPLEMENTATION_COLOR_READ_TYPE)&&!(ke===cr&&(Le.isWebGL2||Ee.has("OES_texture_float")||Ee.has("WEBGL_color_buffer_float")))&&!He){console.error("THREE.WebGLRenderer.readRenderTargetPixels: renderTarget is not in UnsignedByteType or implementation defined type.");return}G>=0&&G<=b.width-K&&q>=0&&q<=b.height-Y&&j.readPixels(G,q,K,Y,ue.convert(je),ue.convert(ke),ye)}finally{const Fe=y!==null?Ae.get(y).__webglFramebuffer:null;we.bindFramebuffer(j.FRAMEBUFFER,Fe)}}},this.copyFramebufferToTexture=function(b,G,q=0){const K=Math.pow(2,-q),Y=Math.floor(G.image.width*K),ye=Math.floor(G.image.height*K);R.setTexture2D(G,0),j.copyTexSubImage2D(j.TEXTURE_2D,q,0,0,b.x,b.y,Y,ye),we.unbindTexture()},this.copyTextureToTexture=function(b,G,q,K=0){const Y=G.image.width,ye=G.image.height,Pe=ue.convert(q.format),Ue=ue.convert(q.type);R.setTexture2D(q,0),j.pixelStorei(j.UNPACK_FLIP_Y_WEBGL,q.flipY),j.pixelStorei(j.UNPACK_PREMULTIPLY_ALPHA_WEBGL,q.premultiplyAlpha),j.pixelStorei(j.UNPACK_ALIGNMENT,q.unpackAlignment),G.isDataTexture?j.texSubImage2D(j.TEXTURE_2D,K,b.x,b.y,Y,ye,Pe,Ue,G.image.data):G.isCompressedTexture?j.compressedTexSubImage2D(j.TEXTURE_2D,K,b.x,b.y,G.mipmaps[0].width,G.mipmaps[0].height,Pe,G.mipmaps[0].data):j.texSubImage2D(j.TEXTURE_2D,K,b.x,b.y,Pe,Ue,G.image),K===0&&q.generateMipmaps&&j.generateMipmap(j.TEXTURE_2D),we.unbindTexture()},this.copyTextureToTexture3D=function(b,G,q,K,Y=0){if(_.isWebGL1Renderer){console.warn("THREE.WebGLRenderer.copyTextureToTexture3D: can only be used with WebGL2.");return}const ye=b.max.x-b.min.x+1,Pe=b.max.y-b.min.y+1,Ue=b.max.z-b.min.z+1,Fe=ue.convert(K.format),je=ue.convert(K.type);let ke;if(K.isData3DTexture)R.setTexture3D(K,0),ke=j.TEXTURE_3D;else if(K.isDataArrayTexture||K.isCompressedArrayTexture)R.setTexture2DArray(K,0),ke=j.TEXTURE_2D_ARRAY;else{console.warn("THREE.WebGLRenderer.copyTextureToTexture3D: only supports THREE.DataTexture3D and THREE.DataTexture2DArray.");return}j.pixelStorei(j.UNPACK_FLIP_Y_WEBGL,K.flipY),j.pixelStorei(j.UNPACK_PREMULTIPLY_ALPHA_WEBGL,K.premultiplyAlpha),j.pixelStorei(j.UNPACK_ALIGNMENT,K.unpackAlignment);const He=j.getParameter(j.UNPACK_ROW_LENGTH),xt=j.getParameter(j.UNPACK_IMAGE_HEIGHT),pn=j.getParameter(j.UNPACK_SKIP_PIXELS),Rt=j.getParameter(j.UNPACK_SKIP_ROWS),pi=j.getParameter(j.UNPACK_SKIP_IMAGES),dt=q.isCompressedTexture?q.mipmaps[Y]:q.image;j.pixelStorei(j.UNPACK_ROW_LENGTH,dt.width),j.pixelStorei(j.UNPACK_IMAGE_HEIGHT,dt.height),j.pixelStorei(j.UNPACK_SKIP_PIXELS,b.min.x),j.pixelStorei(j.UNPACK_SKIP_ROWS,b.min.y),j.pixelStorei(j.UNPACK_SKIP_IMAGES,b.min.z),q.isDataTexture||q.isData3DTexture?j.texSubImage3D(ke,Y,G.x,G.y,G.z,ye,Pe,Ue,Fe,je,dt.data):q.isCompressedArrayTexture?(console.warn("THREE.WebGLRenderer.copyTextureToTexture3D: untested support for compressed srcTexture."),j.compressedTexSubImage3D(ke,Y,G.x,G.y,G.z,ye,Pe,Ue,Fe,dt.data)):j.texSubImage3D(ke,Y,G.x,G.y,G.z,ye,Pe,Ue,Fe,je,dt),j.pixelStorei(j.UNPACK_ROW_LENGTH,He),j.pixelStorei(j.UNPACK_IMAGE_HEIGHT,xt),j.pixelStorei(j.UNPACK_SKIP_PIXELS,pn),j.pixelStorei(j.UNPACK_SKIP_ROWS,Rt),j.pixelStorei(j.UNPACK_SKIP_IMAGES,pi),Y===0&&K.generateMipmaps&&j.generateMipmap(ke),we.unbindTexture()},this.initTexture=function(b){b.isCubeTexture?R.setTextureCube(b,0):b.isData3DTexture?R.setTexture3D(b,0):b.isDataArrayTexture||b.isCompressedArrayTexture?R.setTexture2DArray(b,0):R.setTexture2D(b,0),we.unbindTexture()},this.resetState=function(){A=0,E=0,y=null,we.reset(),Ce.reset()},typeof __THREE_DEVTOOLS__<"u"&&__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent("observe",{detail:this}))}get coordinateSystem(){return Ri}get outputColorSpace(){return this._outputColorSpace}set outputColorSpace(e){this._outputColorSpace=e;const n=this.getContext();n.drawingBufferColorSpace=e===rm?"display-p3":"srgb",n.unpackColorSpace=st.workingColorSpace===Hu?"display-p3":"srgb"}get outputEncoding(){return console.warn("THREE.WebGLRenderer: Property .outputEncoding has been removed. Use .outputColorSpace instead."),this.outputColorSpace===Nt?ls:nE}set outputEncoding(e){console.warn("THREE.WebGLRenderer: Property .outputEncoding has been removed. Use .outputColorSpace instead."),this.outputColorSpace=e===ls?Nt:Bi}get useLegacyLights(){return console.warn("THREE.WebGLRenderer: The property .useLegacyLights has been deprecated. Migrate your lighting according to the following guide: https://discourse.threejs.org/t/updates-to-lighting-in-three-js-r155/53733."),this._useLegacyLights}set useLegacyLights(e){console.warn("THREE.WebGLRenderer: The property .useLegacyLights has been deprecated. Migrate your lighting according to the following guide: https://discourse.threejs.org/t/updates-to-lighting-in-three-js-r155/53733."),this._useLegacyLights=e}}class $D extends TE{}$D.prototype.isWebGL1Renderer=!0;class YD extends Ut{constructor(){super(),this.isScene=!0,this.type="Scene",this.background=null,this.environment=null,this.fog=null,this.backgroundBlurriness=0,this.backgroundIntensity=1,this.overrideMaterial=null,typeof __THREE_DEVTOOLS__<"u"&&__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent("observe",{detail:this}))}copy(e,n){return super.copy(e,n),e.background!==null&&(this.background=e.background.clone()),e.environment!==null&&(this.environment=e.environment.clone()),e.fog!==null&&(this.fog=e.fog.clone()),this.backgroundBlurriness=e.backgroundBlurriness,this.backgroundIntensity=e.backgroundIntensity,e.overrideMaterial!==null&&(this.overrideMaterial=e.overrideMaterial.clone()),this.matrixAutoUpdate=e.matrixAutoUpdate,this}toJSON(e){const n=super.toJSON(e);return this.fog!==null&&(n.object.fog=this.fog.toJSON()),this.backgroundBlurriness>0&&(n.object.backgroundBlurriness=this.backgroundBlurriness),this.backgroundIntensity!==1&&(n.object.backgroundIntensity=this.backgroundIntensity),n}}class cm extends Go{constructor(e){super(),this.isLineBasicMaterial=!0,this.type="LineBasicMaterial",this.color=new Ke(16777215),this.map=null,this.linewidth=1,this.linecap="round",this.linejoin="round",this.fog=!0,this.setValues(e)}copy(e){return super.copy(e),this.color.copy(e.color),this.map=e.map,this.linewidth=e.linewidth,this.linecap=e.linecap,this.linejoin=e.linejoin,this.fog=e.fog,this}}const D_=new B,I_=new B,U_=new Mt,vd=new sm,sc=new Gu;class AE extends Ut{constructor(e=new Jn,n=new cm){super(),this.isLine=!0,this.type="Line",this.geometry=e,this.material=n,this.updateMorphTargets()}copy(e,n){return super.copy(e,n),this.material=Array.isArray(e.material)?e.material.slice():e.material,this.geometry=e.geometry,this}computeLineDistances(){const e=this.geometry;if(e.index===null){const n=e.attributes.position,i=[0];for(let r=1,s=n.count;r<s;r++)D_.fromBufferAttribute(n,r-1),I_.fromBufferAttribute(n,r),i[r]=i[r-1],i[r]+=D_.distanceTo(I_);e.setAttribute("lineDistance",new Zn(i,1))}else console.warn("THREE.Line.computeLineDistances(): Computation only possible with non-indexed BufferGeometry.");return this}raycast(e,n){const i=this.geometry,r=this.matrixWorld,s=e.params.Line.threshold,o=i.drawRange;if(i.boundingSphere===null&&i.computeBoundingSphere(),sc.copy(i.boundingSphere),sc.applyMatrix4(r),sc.radius+=s,e.ray.intersectsSphere(sc)===!1)return;U_.copy(r).invert(),vd.copy(e.ray).applyMatrix4(U_);const a=s/((this.scale.x+this.scale.y+this.scale.z)/3),l=a*a,c=new B,f=new B,h=new B,u=new B,p=this.isLineSegments?2:1,v=i.index,m=i.attributes.position;if(v!==null){const d=Math.max(0,o.start),x=Math.min(v.count,o.start+o.count);for(let _=d,S=x-1;_<S;_+=p){const A=v.getX(_),E=v.getX(_+1);if(c.fromBufferAttribute(m,A),f.fromBufferAttribute(m,E),vd.distanceSqToSegment(c,f,u,h)>l)continue;u.applyMatrix4(this.matrixWorld);const D=e.ray.origin.distanceTo(u);D<e.near||D>e.far||n.push({distance:D,point:h.clone().applyMatrix4(this.matrixWorld),index:_,face:null,faceIndex:null,object:this})}}else{const d=Math.max(0,o.start),x=Math.min(m.count,o.start+o.count);for(let _=d,S=x-1;_<S;_+=p){if(c.fromBufferAttribute(m,_),f.fromBufferAttribute(m,_+1),vd.distanceSqToSegment(c,f,u,h)>l)continue;u.applyMatrix4(this.matrixWorld);const E=e.ray.origin.distanceTo(u);E<e.near||E>e.far||n.push({distance:E,point:h.clone().applyMatrix4(this.matrixWorld),index:_,face:null,faceIndex:null,object:this})}}}updateMorphTargets(){const n=this.geometry.morphAttributes,i=Object.keys(n);if(i.length>0){const r=n[i[0]];if(r!==void 0){this.morphTargetInfluences=[],this.morphTargetDictionary={};for(let s=0,o=r.length;s<o;s++){const a=r[s].name||String(s);this.morphTargetInfluences.push(0),this.morphTargetDictionary[a]=s}}}}}const O_=new B,F_=new B;class qD extends AE{constructor(e,n){super(e,n),this.isLineSegments=!0,this.type="LineSegments"}computeLineDistances(){const e=this.geometry;if(e.index===null){const n=e.attributes.position,i=[];for(let r=0,s=n.count;r<s;r+=2)O_.fromBufferAttribute(n,r),F_.fromBufferAttribute(n,r+1),i[r]=r===0?0:i[r-1],i[r+1]=i[r]+O_.distanceTo(F_);e.setAttribute("lineDistance",new Zn(i,1))}else console.warn("THREE.LineSegments.computeLineDistances(): Computation only possible with non-indexed BufferGeometry.");return this}}class k_ extends Go{constructor(e){super(),this.isMeshStandardMaterial=!0,this.defines={STANDARD:""},this.type="MeshStandardMaterial",this.color=new Ke(16777215),this.roughness=1,this.metalness=0,this.map=null,this.lightMap=null,this.lightMapIntensity=1,this.aoMap=null,this.aoMapIntensity=1,this.emissive=new Ke(0),this.emissiveIntensity=1,this.emissiveMap=null,this.bumpMap=null,this.bumpScale=1,this.normalMap=null,this.normalMapType=iE,this.normalScale=new ze(1,1),this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.roughnessMap=null,this.metalnessMap=null,this.alphaMap=null,this.envMap=null,this.envMapIntensity=1,this.wireframe=!1,this.wireframeLinewidth=1,this.wireframeLinecap="round",this.wireframeLinejoin="round",this.flatShading=!1,this.fog=!0,this.setValues(e)}copy(e){return super.copy(e),this.defines={STANDARD:""},this.color.copy(e.color),this.roughness=e.roughness,this.metalness=e.metalness,this.map=e.map,this.lightMap=e.lightMap,this.lightMapIntensity=e.lightMapIntensity,this.aoMap=e.aoMap,this.aoMapIntensity=e.aoMapIntensity,this.emissive.copy(e.emissive),this.emissiveMap=e.emissiveMap,this.emissiveIntensity=e.emissiveIntensity,this.bumpMap=e.bumpMap,this.bumpScale=e.bumpScale,this.normalMap=e.normalMap,this.normalMapType=e.normalMapType,this.normalScale.copy(e.normalScale),this.displacementMap=e.displacementMap,this.displacementScale=e.displacementScale,this.displacementBias=e.displacementBias,this.roughnessMap=e.roughnessMap,this.metalnessMap=e.metalnessMap,this.alphaMap=e.alphaMap,this.envMap=e.envMap,this.envMapIntensity=e.envMapIntensity,this.wireframe=e.wireframe,this.wireframeLinewidth=e.wireframeLinewidth,this.wireframeLinecap=e.wireframeLinecap,this.wireframeLinejoin=e.wireframeLinejoin,this.flatShading=e.flatShading,this.fog=e.fog,this}}class bE extends Ut{constructor(e,n=1){super(),this.isLight=!0,this.type="Light",this.color=new Ke(e),this.intensity=n}dispose(){}copy(e,n){return super.copy(e,n),this.color.copy(e.color),this.intensity=e.intensity,this}toJSON(e){const n=super.toJSON(e);return n.object.color=this.color.getHex(),n.object.intensity=this.intensity,this.groundColor!==void 0&&(n.object.groundColor=this.groundColor.getHex()),this.distance!==void 0&&(n.object.distance=this.distance),this.angle!==void 0&&(n.object.angle=this.angle),this.decay!==void 0&&(n.object.decay=this.decay),this.penumbra!==void 0&&(n.object.penumbra=this.penumbra),this.shadow!==void 0&&(n.object.shadow=this.shadow.toJSON()),n}}class KD extends bE{constructor(e,n,i){super(e,i),this.isHemisphereLight=!0,this.type="HemisphereLight",this.position.copy(Ut.DEFAULT_UP),this.updateMatrix(),this.groundColor=new Ke(n)}copy(e,n){return super.copy(e,n),this.groundColor.copy(e.groundColor),this}}const _d=new Mt,z_=new B,B_=new B;class ZD{constructor(e){this.camera=e,this.bias=0,this.normalBias=0,this.radius=1,this.blurSamples=8,this.mapSize=new ze(512,512),this.map=null,this.mapPass=null,this.matrix=new Mt,this.autoUpdate=!0,this.needsUpdate=!1,this._frustum=new om,this._frameExtents=new ze(1,1),this._viewportCount=1,this._viewports=[new Dt(0,0,1,1)]}getViewportCount(){return this._viewportCount}getFrustum(){return this._frustum}updateMatrices(e){const n=this.camera,i=this.matrix;z_.setFromMatrixPosition(e.matrixWorld),n.position.copy(z_),B_.setFromMatrixPosition(e.target.matrixWorld),n.lookAt(B_),n.updateMatrixWorld(),_d.multiplyMatrices(n.projectionMatrix,n.matrixWorldInverse),this._frustum.setFromProjectionMatrix(_d),i.set(.5,0,0,.5,0,.5,0,.5,0,0,.5,.5,0,0,0,1),i.multiply(_d)}getViewport(e){return this._viewports[e]}getFrameExtents(){return this._frameExtents}dispose(){this.map&&this.map.dispose(),this.mapPass&&this.mapPass.dispose()}copy(e){return this.camera=e.camera.clone(),this.bias=e.bias,this.radius=e.radius,this.mapSize.copy(e.mapSize),this}clone(){return new this.constructor().copy(this)}toJSON(){const e={};return this.bias!==0&&(e.bias=this.bias),this.normalBias!==0&&(e.normalBias=this.normalBias),this.radius!==1&&(e.radius=this.radius),(this.mapSize.x!==512||this.mapSize.y!==512)&&(e.mapSize=this.mapSize.toArray()),e.camera=this.camera.toJSON(!1).object,delete e.camera.matrix,e}}class QD extends ZD{constructor(){super(new _E(-5,5,5,-5,.5,500)),this.isDirectionalLightShadow=!0}}class JD extends bE{constructor(e,n){super(e,n),this.isDirectionalLight=!0,this.type="DirectionalLight",this.position.copy(Ut.DEFAULT_UP),this.updateMatrix(),this.target=new Ut,this.shadow=new QD}dispose(){this.shadow.dispose()}copy(e){return super.copy(e),this.target=e.target.clone(),this.shadow=e.shadow.clone(),this}}class H_{constructor(e=1,n=0,i=0){return this.radius=e,this.phi=n,this.theta=i,this}set(e,n,i){return this.radius=e,this.phi=n,this.theta=i,this}copy(e){return this.radius=e.radius,this.phi=e.phi,this.theta=e.theta,this}makeSafe(){return this.phi=Math.max(1e-6,Math.min(Math.PI-1e-6,this.phi)),this}setFromVector3(e){return this.setFromCartesianCoords(e.x,e.y,e.z)}setFromCartesianCoords(e,n,i){return this.radius=Math.sqrt(e*e+n*n+i*i),this.radius===0?(this.theta=0,this.phi=0):(this.theta=Math.atan2(e,i),this.phi=Math.acos(Zt(n/this.radius,-1,1))),this}clone(){return new this.constructor().copy(this)}}class e3 extends qD{constructor(e=10,n=10,i=4473924,r=8947848){i=new Ke(i),r=new Ke(r);const s=n/2,o=e/n,a=e/2,l=[],c=[];for(let u=0,p=0,v=-a;u<=n;u++,v+=o){l.push(-a,0,v,a,0,v),l.push(v,0,-a,v,0,a);const g=u===s?i:r;g.toArray(c,p),p+=3,g.toArray(c,p),p+=3,g.toArray(c,p),p+=3,g.toArray(c,p),p+=3}const f=new Jn;f.setAttribute("position",new Zn(l,3)),f.setAttribute("color",new Zn(c,3));const h=new cm({vertexColors:!0,toneMapped:!1});super(f,h),this.type="GridHelper"}dispose(){this.geometry.dispose(),this.material.dispose()}}typeof __THREE_DEVTOOLS__<"u"&&__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent("register",{detail:{revision:nm}}));typeof window<"u"&&(window.__THREE__?console.warn("WARNING: Multiple instances of Three.js being imported."):window.__THREE__=nm);const G_={type:"change"},xd={type:"start"},V_={type:"end"},oc=new sm,W_=new tr,t3=Math.cos(70*HR.DEG2RAD);class n3 extends Es{constructor(e,n){super(),this.object=e,this.domElement=n,this.domElement.style.touchAction="none",this.enabled=!0,this.target=new B,this.cursor=new B,this.minDistance=0,this.maxDistance=1/0,this.minZoom=0,this.maxZoom=1/0,this.minTargetRadius=0,this.maxTargetRadius=1/0,this.minPolarAngle=0,this.maxPolarAngle=Math.PI,this.minAzimuthAngle=-1/0,this.maxAzimuthAngle=1/0,this.enableDamping=!1,this.dampingFactor=.05,this.enableZoom=!0,this.zoomSpeed=1,this.enableRotate=!0,this.rotateSpeed=1,this.enablePan=!0,this.panSpeed=1,this.screenSpacePanning=!0,this.keyPanSpeed=7,this.zoomToCursor=!1,this.autoRotate=!1,this.autoRotateSpeed=2,this.keys={LEFT:"ArrowLeft",UP:"ArrowUp",RIGHT:"ArrowRight",BOTTOM:"ArrowDown"},this.mouseButtons={LEFT:Rs.ROTATE,MIDDLE:Rs.DOLLY,RIGHT:Rs.PAN},this.touches={ONE:Ps.ROTATE,TWO:Ps.DOLLY_PAN},this.target0=this.target.clone(),this.position0=this.object.position.clone(),this.zoom0=this.object.zoom,this._domElementKeyEvents=null,this.getPolarAngle=function(){return a.phi},this.getAzimuthalAngle=function(){return a.theta},this.getDistance=function(){return this.object.position.distanceTo(this.target)},this.listenToKeyEvents=function(P){P.addEventListener("keydown",le),this._domElementKeyEvents=P},this.stopListenToKeyEvents=function(){this._domElementKeyEvents.removeEventListener("keydown",le),this._domElementKeyEvents=null},this.saveState=function(){i.target0.copy(i.target),i.position0.copy(i.object.position),i.zoom0=i.object.zoom},this.reset=function(){i.target.copy(i.target0),i.object.position.copy(i.position0),i.object.zoom=i.zoom0,i.object.updateProjectionMatrix(),i.dispatchEvent(G_),i.update(),s=r.NONE},this.update=function(){const P=new B,re=new Rr().setFromUnitVectors(e.up,new B(0,1,0)),me=re.clone().invert(),ue=new B,Ce=new Rr,Xe=new B,Qe=2*Math.PI;return function(he=null){const U=i.object.position;P.copy(U).sub(i.target),P.applyQuaternion(re),a.setFromVector3(P),i.autoRotate&&s===r.NONE&&H(M(he)),i.enableDamping?(a.theta+=l.theta*i.dampingFactor,a.phi+=l.phi*i.dampingFactor):(a.theta+=l.theta,a.phi+=l.phi);let fe=i.minAzimuthAngle,de=i.maxAzimuthAngle;isFinite(fe)&&isFinite(de)&&(fe<-Math.PI?fe+=Qe:fe>Math.PI&&(fe-=Qe),de<-Math.PI?de+=Qe:de>Math.PI&&(de-=Qe),fe<=de?a.theta=Math.max(fe,Math.min(de,a.theta)):a.theta=a.theta>(fe+de)/2?Math.max(fe,a.theta):Math.min(de,a.theta)),a.phi=Math.max(i.minPolarAngle,Math.min(i.maxPolarAngle,a.phi)),a.makeSafe(),i.enableDamping===!0?i.target.addScaledVector(f,i.dampingFactor):i.target.add(f),i.target.sub(i.cursor),i.target.clampLength(i.minTargetRadius,i.maxTargetRadius),i.target.add(i.cursor),i.zoomToCursor&&E||i.object.isOrthographicCamera?a.radius=z(a.radius):a.radius=z(a.radius*c),P.setFromSpherical(a),P.applyQuaternion(me),U.copy(i.target).add(P),i.object.lookAt(i.target),i.enableDamping===!0?(l.theta*=1-i.dampingFactor,l.phi*=1-i.dampingFactor,f.multiplyScalar(1-i.dampingFactor)):(l.set(0,0,0),f.set(0,0,0));let Ne=!1;if(i.zoomToCursor&&E){let Re=null;if(i.object.isPerspectiveCamera){const et=P.length();Re=z(et*c);const tt=et-Re;i.object.position.addScaledVector(S,tt),i.object.updateMatrixWorld()}else if(i.object.isOrthographicCamera){const et=new B(A.x,A.y,0);et.unproject(i.object),i.object.zoom=Math.max(i.minZoom,Math.min(i.maxZoom,i.object.zoom/c)),i.object.updateProjectionMatrix(),Ne=!0;const tt=new B(A.x,A.y,0);tt.unproject(i.object),i.object.position.sub(tt).add(et),i.object.updateMatrixWorld(),Re=P.length()}else console.warn("WARNING: OrbitControls.js encountered an unknown camera type - zoom to cursor disabled."),i.zoomToCursor=!1;Re!==null&&(this.screenSpacePanning?i.target.set(0,0,-1).transformDirection(i.object.matrix).multiplyScalar(Re).add(i.object.position):(oc.origin.copy(i.object.position),oc.direction.set(0,0,-1).transformDirection(i.object.matrix),Math.abs(i.object.up.dot(oc.direction))<t3?e.lookAt(i.target):(W_.setFromNormalAndCoplanarPoint(i.object.up,i.target),oc.intersectPlane(W_,i.target))))}else i.object.isOrthographicCamera&&(i.object.zoom=Math.max(i.minZoom,Math.min(i.maxZoom,i.object.zoom/c)),i.object.updateProjectionMatrix(),Ne=!0);return c=1,E=!1,Ne||ue.distanceToSquared(i.object.position)>o||8*(1-Ce.dot(i.object.quaternion))>o||Xe.distanceToSquared(i.target)>0?(i.dispatchEvent(G_),ue.copy(i.object.position),Ce.copy(i.object.quaternion),Xe.copy(i.target),!0):!1}}(),this.dispose=function(){i.domElement.removeEventListener("contextmenu",Me),i.domElement.removeEventListener("pointerdown",Ae),i.domElement.removeEventListener("pointercancel",w),i.domElement.removeEventListener("wheel",se),i.domElement.removeEventListener("pointermove",R),i.domElement.removeEventListener("pointerup",w),i._domElementKeyEvents!==null&&(i._domElementKeyEvents.removeEventListener("keydown",le),i._domElementKeyEvents=null)};const i=this,r={NONE:-1,ROTATE:0,DOLLY:1,PAN:2,TOUCH_ROTATE:3,TOUCH_PAN:4,TOUCH_DOLLY_PAN:5,TOUCH_DOLLY_ROTATE:6};let s=r.NONE;const o=1e-6,a=new H_,l=new H_;let c=1;const f=new B,h=new ze,u=new ze,p=new ze,v=new ze,g=new ze,m=new ze,d=new ze,x=new ze,_=new ze,S=new B,A=new ze;let E=!1;const y=[],D={};function M(P){return P!==null?2*Math.PI/60*i.autoRotateSpeed*P:2*Math.PI/60/60*i.autoRotateSpeed}function T(P){const re=Math.abs(P)/(100*(window.devicePixelRatio|0));return Math.pow(.95,i.zoomSpeed*re)}function H(P){l.theta-=P}function F(P){l.phi-=P}const Q=function(){const P=new B;return function(me,ue){P.setFromMatrixColumn(ue,0),P.multiplyScalar(-me),f.add(P)}}(),L=function(){const P=new B;return function(me,ue){i.screenSpacePanning===!0?P.setFromMatrixColumn(ue,1):(P.setFromMatrixColumn(ue,0),P.crossVectors(i.object.up,P)),P.multiplyScalar(me),f.add(P)}}(),k=function(){const P=new B;return function(me,ue){const Ce=i.domElement;if(i.object.isPerspectiveCamera){const Xe=i.object.position;P.copy(Xe).sub(i.target);let Qe=P.length();Qe*=Math.tan(i.object.fov/2*Math.PI/180),Q(2*me*Qe/Ce.clientHeight,i.object.matrix),L(2*ue*Qe/Ce.clientHeight,i.object.matrix)}else i.object.isOrthographicCamera?(Q(me*(i.object.right-i.object.left)/i.object.zoom/Ce.clientWidth,i.object.matrix),L(ue*(i.object.top-i.object.bottom)/i.object.zoom/Ce.clientHeight,i.object.matrix)):(console.warn("WARNING: OrbitControls.js encountered an unknown camera type - pan disabled."),i.enablePan=!1)}}();function V(P){i.object.isPerspectiveCamera||i.object.isOrthographicCamera?c/=P:(console.warn("WARNING: OrbitControls.js encountered an unknown camera type - dolly/zoom disabled."),i.enableZoom=!1)}function Z(P){i.object.isPerspectiveCamera||i.object.isOrthographicCamera?c*=P:(console.warn("WARNING: OrbitControls.js encountered an unknown camera type - dolly/zoom disabled."),i.enableZoom=!1)}function N(P,re){if(!i.zoomToCursor)return;E=!0;const me=i.domElement.getBoundingClientRect(),ue=P-me.left,Ce=re-me.top,Xe=me.width,Qe=me.height;A.x=ue/Xe*2-1,A.y=-(Ce/Qe)*2+1,S.set(A.x,A.y,1).unproject(i.object).sub(i.object.position).normalize()}function z(P){return Math.max(i.minDistance,Math.min(i.maxDistance,P))}function W(P){h.set(P.clientX,P.clientY)}function ee(P){N(P.clientX,P.clientX),d.set(P.clientX,P.clientY)}function ne(P){v.set(P.clientX,P.clientY)}function O(P){u.set(P.clientX,P.clientY),p.subVectors(u,h).multiplyScalar(i.rotateSpeed);const re=i.domElement;H(2*Math.PI*p.x/re.clientHeight),F(2*Math.PI*p.y/re.clientHeight),h.copy(u),i.update()}function X(P){x.set(P.clientX,P.clientY),_.subVectors(x,d),_.y>0?V(T(_.y)):_.y<0&&Z(T(_.y)),d.copy(x),i.update()}function J(P){g.set(P.clientX,P.clientY),m.subVectors(g,v).multiplyScalar(i.panSpeed),k(m.x,m.y),v.copy(g),i.update()}function ie(P){N(P.clientX,P.clientY),P.deltaY<0?Z(T(P.deltaY)):P.deltaY>0&&V(T(P.deltaY)),i.update()}function te(P){let re=!1;switch(P.code){case i.keys.UP:P.ctrlKey||P.metaKey||P.shiftKey?F(2*Math.PI*i.rotateSpeed/i.domElement.clientHeight):k(0,i.keyPanSpeed),re=!0;break;case i.keys.BOTTOM:P.ctrlKey||P.metaKey||P.shiftKey?F(-2*Math.PI*i.rotateSpeed/i.domElement.clientHeight):k(0,-i.keyPanSpeed),re=!0;break;case i.keys.LEFT:P.ctrlKey||P.metaKey||P.shiftKey?H(2*Math.PI*i.rotateSpeed/i.domElement.clientHeight):k(i.keyPanSpeed,0),re=!0;break;case i.keys.RIGHT:P.ctrlKey||P.metaKey||P.shiftKey?H(-2*Math.PI*i.rotateSpeed/i.domElement.clientHeight):k(-i.keyPanSpeed,0),re=!0;break}re&&(P.preventDefault(),i.update())}function pe(P){if(y.length===1)h.set(P.pageX,P.pageY);else{const re=Ze(P),me=.5*(P.pageX+re.x),ue=.5*(P.pageY+re.y);h.set(me,ue)}}function xe(P){if(y.length===1)v.set(P.pageX,P.pageY);else{const re=Ze(P),me=.5*(P.pageX+re.x),ue=.5*(P.pageY+re.y);v.set(me,ue)}}function _e(P){const re=Ze(P),me=P.pageX-re.x,ue=P.pageY-re.y,Ce=Math.sqrt(me*me+ue*ue);d.set(0,Ce)}function Ie(P){i.enableZoom&&_e(P),i.enablePan&&xe(P)}function j(P){i.enableZoom&&_e(P),i.enableRotate&&pe(P)}function Oe(P){if(y.length==1)u.set(P.pageX,P.pageY);else{const me=Ze(P),ue=.5*(P.pageX+me.x),Ce=.5*(P.pageY+me.y);u.set(ue,Ce)}p.subVectors(u,h).multiplyScalar(i.rotateSpeed);const re=i.domElement;H(2*Math.PI*p.x/re.clientHeight),F(2*Math.PI*p.y/re.clientHeight),h.copy(u)}function Ee(P){if(y.length===1)g.set(P.pageX,P.pageY);else{const re=Ze(P),me=.5*(P.pageX+re.x),ue=.5*(P.pageY+re.y);g.set(me,ue)}m.subVectors(g,v).multiplyScalar(i.panSpeed),k(m.x,m.y),v.copy(g)}function Le(P){const re=Ze(P),me=P.pageX-re.x,ue=P.pageY-re.y,Ce=Math.sqrt(me*me+ue*ue);x.set(0,Ce),_.set(0,Math.pow(x.y/d.y,i.zoomSpeed)),V(_.y),d.copy(x);const Xe=(P.pageX+re.x)*.5,Qe=(P.pageY+re.y)*.5;N(Xe,Qe)}function we(P){i.enableZoom&&Le(P),i.enablePan&&Ee(P)}function it(P){i.enableZoom&&Le(P),i.enableRotate&&Oe(P)}function Ae(P){i.enabled!==!1&&(y.length===0&&(i.domElement.setPointerCapture(P.pointerId),i.domElement.addEventListener("pointermove",R),i.domElement.addEventListener("pointerup",w)),De(P),P.pointerType==="touch"?be(P):$(P))}function R(P){i.enabled!==!1&&(P.pointerType==="touch"?ve(P):ae(P))}function w(P){Be(P),y.length===0&&(i.domElement.releasePointerCapture(P.pointerId),i.domElement.removeEventListener("pointermove",R),i.domElement.removeEventListener("pointerup",w)),i.dispatchEvent(V_),s=r.NONE}function $(P){let re;switch(P.button){case 0:re=i.mouseButtons.LEFT;break;case 1:re=i.mouseButtons.MIDDLE;break;case 2:re=i.mouseButtons.RIGHT;break;default:re=-1}switch(re){case Rs.DOLLY:if(i.enableZoom===!1)return;ee(P),s=r.DOLLY;break;case Rs.ROTATE:if(P.ctrlKey||P.metaKey||P.shiftKey){if(i.enablePan===!1)return;ne(P),s=r.PAN}else{if(i.enableRotate===!1)return;W(P),s=r.ROTATE}break;case Rs.PAN:if(P.ctrlKey||P.metaKey||P.shiftKey){if(i.enableRotate===!1)return;W(P),s=r.ROTATE}else{if(i.enablePan===!1)return;ne(P),s=r.PAN}break;default:s=r.NONE}s!==r.NONE&&i.dispatchEvent(xd)}function ae(P){switch(s){case r.ROTATE:if(i.enableRotate===!1)return;O(P);break;case r.DOLLY:if(i.enableZoom===!1)return;X(P);break;case r.PAN:if(i.enablePan===!1)return;J(P);break}}function se(P){i.enabled===!1||i.enableZoom===!1||s!==r.NONE||(P.preventDefault(),i.dispatchEvent(xd),ie(P),i.dispatchEvent(V_))}function le(P){i.enabled===!1||i.enablePan===!1||te(P)}function be(P){switch(oe(P),y.length){case 1:switch(i.touches.ONE){case Ps.ROTATE:if(i.enableRotate===!1)return;pe(P),s=r.TOUCH_ROTATE;break;case Ps.PAN:if(i.enablePan===!1)return;xe(P),s=r.TOUCH_PAN;break;default:s=r.NONE}break;case 2:switch(i.touches.TWO){case Ps.DOLLY_PAN:if(i.enableZoom===!1&&i.enablePan===!1)return;Ie(P),s=r.TOUCH_DOLLY_PAN;break;case Ps.DOLLY_ROTATE:if(i.enableZoom===!1&&i.enableRotate===!1)return;j(P),s=r.TOUCH_DOLLY_ROTATE;break;default:s=r.NONE}break;default:s=r.NONE}s!==r.NONE&&i.dispatchEvent(xd)}function ve(P){switch(oe(P),s){case r.TOUCH_ROTATE:if(i.enableRotate===!1)return;Oe(P),i.update();break;case r.TOUCH_PAN:if(i.enablePan===!1)return;Ee(P),i.update();break;case r.TOUCH_DOLLY_PAN:if(i.enableZoom===!1&&i.enablePan===!1)return;we(P),i.update();break;case r.TOUCH_DOLLY_ROTATE:if(i.enableZoom===!1&&i.enableRotate===!1)return;it(P),i.update();break;default:s=r.NONE}}function Me(P){i.enabled!==!1&&P.preventDefault()}function De(P){y.push(P.pointerId)}function Be(P){delete D[P.pointerId];for(let re=0;re<y.length;re++)if(y[re]==P.pointerId){y.splice(re,1);return}}function oe(P){let re=D[P.pointerId];re===void 0&&(re=new ze,D[P.pointerId]=re),re.set(P.pageX,P.pageY)}function Ze(P){const re=P.pointerId===y[0]?y[1]:y[0];return D[re]}i.domElement.addEventListener("contextmenu",Me),i.domElement.addEventListener("pointerdown",Ae),i.domElement.addEventListener("pointercancel",w),i.domElement.addEventListener("wheel",se,{passive:!1}),this.update()}}const j_=new B(2.4,-1.9,1.9),X_=new B(.15,0,.85);function $_(t,e,n){const i={},r={};for(const a of t.links){const l=new ci;l.name=a.name,i[a.name]=l;const c=n(a);if(c)for(const f of a.visuals){const h=new Pi(e[f.mesh],c);h.position.fromArray(f.xyz),h.rotation.set(f.rpy[0],f.rpy[1],f.rpy[2],"ZYX"),l.add(h)}}const s=new Set;for(const a of t.joints){const l=new ci;l.position.fromArray(a.xyz),l.rotation.set(a.rpy[0],a.rpy[1],a.rpy[2],"ZYX");const c=new ci;l.add(c),c.add(i[a.child]),i[a.parent].add(l),s.add(a.child),r[a.name]={...a,motion:c,axisV:new B().fromArray(a.axis).normalize()}}const o=new ci;for(const a of t.links)s.has(a.name)||o.add(i[a.name]);return{root:o,joints:r}}function yd(t,e){const n=t.joints,i=r=>{const s=n[r];return s?s.mimic?s.mimic.mult*i(s.mimic.joint)+s.mimic.off:e[r]??0:0};for(const r in n){const s=n[r];s.type==="revolute"||s.type==="continuous"?s.motion.quaternion.setFromAxisAngle(s.axisV,i(r)):s.type==="prismatic"&&s.motion.position.copy(s.axisV).multiplyScalar(i(r))}}class i3{renderer;scene=new YD;cam=new Nn(40,1,.05,60);world=new ci;base=new ci;controls;follow=!0;model=null;failed=null;live=null;ghost=null;ghostPose=null;ghostOn=!1;target=null;cur=null;dirty=!0;lastQ=0;odomSeen=!1;trailPos=new Float32Array(4e3*3);trailN=0;trailGeo=new Jn;host=null;ro=new ResizeObserver(()=>this.fit());raf=0;last=performance.now();unsub=[];constructor(){const e=this.renderer=new TE({antialias:!0});e.setPixelRatio(Math.min(devicePixelRatio||1,2)),e.outputColorSpace=Nt,e.domElement.style.cssText="position:absolute;inset:0;width:100%;height:100%;display:block;outline:none",this.scene.background=new Ke("#f4f4f5"),this.cam.up.set(0,0,1),this.cam.position.copy(j_),this.controls=new n3(this.cam,e.domElement),this.controls.target.copy(X_),this.controls.enableDamping=!1,this.controls.update(),this.controls.addEventListener("change",()=>{this.dirty=!0}),this.scene.add(new KD(16777215,10265519,1.6));const n=new JD(16777215,1.6);n.position.set(2,-3,5),this.scene.add(n);const i=new e3(12,48,10592682,13948120);i.rotation.x=Math.PI/2,this.scene.add(i),this.scene.add(this.world),this.world.add(this.base),this.trailGeo.setAttribute("position",new En(this.trailPos,3)),this.trailGeo.setDrawRange(0,0),this.world.add(new AE(this.trailGeo,new cm({color:3887064})))}mount(e){this.host&&(this.ro.unobserve(this.host),this.renderer.domElement.remove()),this.host=e,cancelAnimationFrame(this.raf),this.unsub.forEach(n=>n()),this.unsub=[],e&&(e.prepend(this.renderer.domElement),this.ro.observe(e),this.fit(),this.unsub.push(ht.sub("names",()=>{this.target=null,this.cur=null,this.onQ()}),ht.sub("q",()=>this.onQ()),ht.sub("odom",()=>this.onOdom())),this.onQ(),ht.odom&&this.onOdom(),this.dirty=!0,this.last=performance.now(),this.raf=requestAnimationFrame(n=>this.frame(n)))}async load(e){if(!(!e||this.model||this.failed))try{const n=await(await fetch("/static/"+e)).json(),i=await(await fetch("/static/"+n.bin)).arrayBuffer(),r=n.meshes.map(l=>{const c=new Uint16Array(i,l.pos[0],l.nv*3),f=new Float32Array(l.nv*3);for(let u=0;u<l.nv*3;u++){const p=u%3;f[u]=l.lo[p]+c[u]/65535*l.span[p]}const h=new Jn;return h.setAttribute("position",new En(f,3)),h.setIndex(new En(l.idx32?new Uint32Array(i,l.idx[0],l.nf*3):new Uint16Array(i,l.idx[0],l.nf*3),1)),h.computeVertexNormals(),h}),s={},o=l=>s[l.color]||(s[l.color]=new k_({color:l.color,roughness:.55,metalness:.05})),a=new k_({color:3887064,transparent:!0,opacity:.22,depthWrite:!1});this.model=n,this.live=$_(n,r,o),this.base.add(this.live.root),this.ghost=$_(n,r,l=>/^(arm_|gripper_)/.test(l.name)?a:null),this.base.add(this.ghost.root),this.ghost.root.visible=this.ghostOn,this.target=null,this.cur=null,this.onQ(),this.dirty=!0}catch(n){this.failed=String(n)}}setGhostPose(e){this.ghostPose=e,this.poseGhost()}setGhost(e){this.ghostOn=e,this.ghost&&(this.ghost.root.visible=e),this.poseGhost()}get ghostShown(){return this.ghostOn}poseGhost(){this.ghost&&this.ghostOn&&yd(this.ghost,{...this.cur||{},...this.ghostPose||{}}),this.dirty=!0}status(){return this.failed?"failed":this.live?this.target?performance.now()-this.lastQ>3e3?"stale":null:"wait":"model"}home(){this.cam.position.copy(j_).add(this.base.position),this.controls.target.copy(X_).add(this.base.position),this.controls.update(),this.dirty=!0}onQ(){if(!ht.names||!ht.q||!this.live)return;this.lastQ=ht.qAt;const e=ht.names,n=ht.q;this.target=Object.fromEntries(e.map((i,r)=>[i,n[r]])),this.cur||(this.cur={...this.target},yd(this.live,this.cur)),this.dirty=!0}onOdom(){const e=ht.odom,n=new Rr(e.q[0],e.q[1],e.q[2],e.q[3]).invert(),i=new B().fromArray(e.p).applyQuaternion(n).negate(),r=this.base.position.distanceTo(i),s=this.base.position.clone();if(this.base.quaternion.copy(n),this.base.position.copy(i),!this.odomSeen||r>.005){const o=this.trailPos.length/3;if(this.trailN<o?(this.trailPos.set([i.x,i.y,.002],this.trailN*3),this.trailN++):(this.trailPos.copyWithin(0,3),this.trailPos.set([i.x,i.y,.002],(o-1)*3)),this.trailGeo.attributes.position.needsUpdate=!0,this.trailGeo.setDrawRange(0,this.trailN),this.follow&&this.odomSeen){const a=i.clone().sub(s);this.cam.position.add(a),this.controls.target.add(a)}this.odomSeen=!0,this.dirty=!0}}fit(){const e=this.host;if(!e)return;const n=e.clientWidth,i=e.clientHeight;!n||!i||(this.renderer.setSize(n,i,!1),this.cam.aspect=n/i,this.cam.updateProjectionMatrix(),this.dirty=!0)}frame(e){this.raf=requestAnimationFrame(i=>this.frame(i));const n=Math.min(.1,(e-this.last)/1e3);if(this.last=e,document.visibilityState==="visible"){if(this.target&&this.cur&&this.live){const i=1-Math.exp(-n/.04);let r=!1;for(const s in this.target){const o=this.target[s]-this.cur[s];Math.abs(o)>1e-5&&(this.cur[s]+=o*i,r=!0)}r&&(yd(this.live,this.cur),this.poseGhost(),this.dirty=!0)}this.dirty&&(this.renderer.render(this.scene,this.cam),this.dirty=!1)}}}const ii=new i3;function r3(){const t=I.useRef(null),e=nt(v=>v.model),n=nt(v=>v.startJoints),i=nt(v=>v.session.homing),r=nt(v=>v.health.robot)||{},[s,o]=I.useState(()=>an.get("odom",!1)),[a,l]=I.useState(!0);Or(1e3),Kp(()=>({hz:30,odom:s}),[s]),I.useEffect(()=>{ii.load(e)},[e]),I.useEffect(()=>(ii.mount(t.current),()=>ii.mount(null)),[]);const c=/^driving/.test(i||"");I.useEffect(()=>{ii.setGhostPose(n),ii.setGhost(c)},[n,c]),I.useEffect(()=>{ii.follow=a},[a]);const f=ii.status(),h=f==="wait"&&r.feed&&r.feed!=="running"?"feed":f,u=h?{title:{model:"Loading the robot model…",failed:"Robot model failed to load",feed:"Robot data "+(r.feed||"off"),wait:"Waiting for joint states…",stale:"No joint states for 3 s"}[h],text:h==="failed"?ii.failed:h==="feed"?r.why||"":"Motion and safety don't depend on this view.",kind:h==="failed"?"err":void 0}:null,p=ii.model;return C.jsx(Zp,{id:"p-sim",title:"3D Sim",notice:u,tools:C.jsxs(C.Fragment,{children:[C.jsx("button",{className:"tg hit"+(s?" on":""),onClick:()=>{o(!s),an.set("odom",!s)},title:"Base position and trail from odometry. Off by default: reading it costs the robot ~5 % of a core (TF), and the base mostly stands still",children:"Odometry"}),C.jsx("button",{className:"tg hit"+(a?" on":""),onClick:()=>l(!a),title:"Keep the camera on the robot",children:"Follow"}),C.jsx("button",{className:"tg hit",onClick:()=>ii.home(),title:"Back to the default view",children:"View"})]}),children:C.jsx("div",{className:"pbody sim",ref:t,children:p&&C.jsxs("span",{className:"simtag",children:[p.robot," · ",ht.q?"live":"—",c?" · ghost: start pose":""]})})})}const um=[{id:"cams",title:"Cameras",size:27,min:20,el:C.jsx(UC,{})},{id:"sim",title:"3D Sim",size:40,min:18,el:C.jsx(r3,{})},{id:"conv",title:"Conversation",size:33,min:24,el:C.jsx(BC,{})}],qr=um.map(t=>t.id);function s3(){const[t,e]=I.useState(()=>{const o=an.get("panes",qr);return Array.isArray(o)&&o.length?o.filter(a=>qr.includes(a)):qr}),n=o=>e(a=>{const l=a.includes(o)?a.length>1?a.filter(c=>c!==o):a:qr.filter(c=>c===o||a.includes(c));return an.set("panes",l),l}),i=()=>{e(qr),an.set("panes",qr);try{for(const o of Object.keys(localStorage))o.startsWith("react-resizable-panels:v2-operate")&&localStorage.removeItem(o)}catch{}s(o=>o+1)},[r,s]=I.useState(0);return{shown:t,toggle:n,reset:i,gen:r}}function o3({panes:t}){const[e,n]=I.useState(!1);return C.jsxs(gS,{open:e,onOpenChange:n,children:[C.jsx(vS,{asChild:!0,children:C.jsx("button",{className:"pill hit",style:{flex:"none"},title:"Show / hide panes (1-3); drag the gaps to resize",children:"Panes ▾"})}),C.jsx(_S,{children:C.jsxs(xS,{className:"pop",align:"end",sideOffset:8,style:{width:220},children:[um.map((i,r)=>C.jsxs("label",{children:[C.jsx("input",{type:"checkbox",checked:t.shown.includes(i.id),onChange:()=>t.toggle(i.id)}),i.title,C.jsx("small",{children:r+1})]},i.id)),C.jsxs("button",{className:"go",onClick:()=>{t.reset(),n(!1)},children:["Reset layout ",C.jsx("kbd",{children:"0"})]})]})})]})}function a3({panes:t}){I.useEffect(()=>il(n=>n==="0"?(t.reset(),!0):/^[1-3]$/.test(n)?(t.toggle(qr[+n-1]),!0):!1),[t]);const e=um.filter(n=>t.shown.includes(n.id));return C.jsx("div",{className:"screen",children:C.jsx(VS,{direction:"horizontal",autoSaveId:"v2-operate-"+e.map(n=>n.id).join("-"),children:e.map((n,i)=>C.jsxs(I.Fragment,{children:[i>0&&C.jsx(WS,{className:"gutter"}),C.jsx(AS,{id:n.id,order:i,defaultSize:n.size*100/e.reduce((r,s)=>r+s.size,0),minSize:n.min,children:n.el})]},n.id))},t.gen+e.map(n=>n.id).join())})}const la={get(t,e){try{const n=localStorage.getItem(t);return n===null?e:JSON.parse(n)}catch{return e}},set(t,e){try{localStorage.setItem(t,JSON.stringify(e))}catch{}}},l3={tools:"Tool brain (Gemma, Edge-LLM)",llm:"Chat only (no tools)",echo:"Echo (no LLM)"},Sd=(t,e)=>(t.roles.find(n=>n.id===e)||{}).name||String(e||"").replace(/_/g," ");function Y_(t,e){if(e.scenario==="live"){const n={edge:"tools",echo:"echo"}[(t.setup.settings||{}).brain]||"llm";return{id:"live",name:"Live, no scenario",role:e.role||"fast_food_counter",live:!0,options:{brain:n,greet:"auto",filler_after_s:.8},adhoc:!0}}return t.scenarios.find(n=>n.id===e.scenario&&!n.error&&n.live)||null}function c3(t,e,n){const i=t.setup.settings||{},r=t.gate;return e==="Motion gate"&&r&&r[0]==="stop"||e==="Arms at start pose"&&n!=="ok"&&(t.setup.poses||{})[i.start_pose]?{label:"Hold: RESET",hold:!0}:e==="Start pose"?{label:"Save a pose (classic page)",classic:"/#setup"}:e==="Brain"&&(i.brain==="local"||i.brain==="edge")?t.setup.llm_job?{label:`${t.setup.llm_job.action}ing…`,off:!0}:{label:`Start ${i.brain==="local"?"llama.cpp":"Edge-LLM"}`,cmd:{cmd:"llm",action:"start",brain:i.brain}}:null}function u3({s:t,it:e}){const[n,i,r]=e,s=i!=="ok"?c3(t,n,i):null,[o,a]=I.useState(!1);return C.jsxs("div",{className:"ck "+(i==="ok"?"":i),children:[C.jsx("i",{className:"dot "+i}),C.jsx("b",{children:n}),C.jsx("span",{children:r}),i!=="ok"&&iv[n]&&C.jsx("em",{children:iv[n]}),s&&(s.hold?C.jsx("button",{className:"btn fixb pri hit"+(o?" holding":""),onPointerDown:l=>{l.button||(l.currentTarget.setPointerCapture?.(l.pointerId),a(!0),Ta("B"))},onPointerUp:()=>{a(!1),Ni("B")},onPointerCancel:()=>{a(!1),Ni("B")},children:s.label}):s.classic?C.jsx("a",{className:"btn fixb hit",style:{display:"inline-flex",alignItems:"center",textDecoration:"none",color:"inherit"},href:s.classic,children:s.label}):C.jsx("button",{className:"btn fixb hit",disabled:s.off,onClick:()=>s.cmd&&Kc(s.cmd),children:s.label}))]})}function f3(){const t=nt();Or(1e3),Kp(()=>({hz:2}),[]);const[e,n]=I.useState(()=>la.get("persona",null)),[i,r]=I.useState(()=>la.get("go",{scenario:"counter_live"})),[s,o]=I.useState("1.7b");I.useEffect(()=>{t.session.tts&&o(t.session.tts)},[t.session.tts]);const a=$b(t).sort((F,Q)=>nu[Q[1]]-nu[F[1]]),l=a.filter(F=>F[1]==="bad").length,c=a.filter(F=>F[1]==="warn").length,f=Y_(t,i),h=t.personas.find(F=>F.id===e)||t.personas.find(F=>F.id===f?.persona)||t.personas[0]||null,u=t.setup.settings||{},p=f&&(f.options||{}).brain||"llm",v=p==="tools"?"edge":p==="echo"?"echo":u.brain,g=(t.setup.brains||[]).find(F=>F.id===v),m=(t.health.llms||{})[v],d=!g||g.id==="echo"||m&&m.ok,x=g?p==="tools"?"Tool brain · "+(m&&m.ok?m.ms+" ms":"Edge-LLM down"):g.id==="echo"?"Echo (no LLM)":((t.health.running||{})[g.id]||g.name)+" · "+(m&&m.ok?m.ms+" ms":g.id==="local"?"starts at Go live":"down"):"–",_=t.session,S=_.live&&_.ready===!1,A=_.live||!!_.busy,E=(h?.name||"").replace(/^The /,""),y=_.busy?`Session ${_.busy}…`:S?`Starting ${E}: loading speech models (about 30 s).`:_.live?`Live: ${_.persona} · ${_.scenario&&_.scenario!=="live"?(_.scenario_name||_.scenario)+" · ":""}${Sd(t,_.role)}${_.mode==="tools"?" · tool brain":""} since ${new Date(DT(_.since||0)).toTimeString().slice(0,5)}. END SESSION (hold E) to change it.`:l?`${l} to fix in Preflight first.`:"Ready when you are.",D=!A&&!!h&&!!f,M=()=>{D&&(gh("Operate"),Kc({cmd:"golive",persona:h.id,scenario:f.id,role:f.role,tts:s}))};I.useEffect(()=>il(F=>F==="g"?(M(),!0):!1));const T=F=>{const Q=F.startsWith("live:")?{scenario:"live",role:F.slice(5)}:{scenario:F};r(Q),la.set("go",Q);const L=Y_(t,Q);L&&!L.adhoc&&L.persona&&t.personas.some(k=>k.id===L.persona)&&(n(L.persona),la.set("persona",L.persona))},H=t.scenarios.filter(F=>F.live&&!F.error);return C.jsx("div",{className:"screen",children:C.jsxs("div",{className:"setmain",children:[C.jsxs("section",{className:"pane",style:{flex:"1 1 0"},children:[C.jsxs("div",{className:"ph",children:[C.jsx("h2",{children:"Preflight"}),C.jsx("div",{className:"tools",children:C.jsx("span",{className:"hint",children:l||c?`${l} to fix · ${c} to check`:"all clear"})})]}),C.jsx("div",{className:"stbody",children:a.map(F=>C.jsx(u3,{s:t,it:F},F[0]))}),C.jsxs("div",{className:"foot",children:[C.jsx("span",{className:"hint",children:"Live from the robot. Nothing here moves it, except a RESET you hold (it drives the arms to the start pose)."}),C.jsx("a",{className:"hint",href:"/#setup",children:"Personas, roles, start pose, LLM, audio: classic page"})]})]}),C.jsxs("div",{className:"gobar",children:[C.jsxs("div",{className:"gb-who",children:[C.jsx("div",{className:"av",style:{background:h?jS(h.id,t.personas):"var(--faint)"},children:E[0]||"?"}),C.jsxs("div",{className:"gb-f",children:[C.jsx("label",{className:"lbl",htmlFor:"gb-p",children:"Persona"}),C.jsxs("select",{id:"gb-p",value:h?.id||"",disabled:A,onChange:F=>{n(F.target.value),la.set("persona",F.target.value)},children:[!h&&C.jsx("option",{value:"",children:"pick a persona"}),t.personas.map(F=>C.jsx("option",{value:F.id,children:F.name},F.id))]})]})]}),C.jsxs("div",{className:"gb-f",children:[C.jsx("label",{className:"lbl",htmlFor:"gb-s",children:"Scenario"}),C.jsxs("select",{id:"gb-s",value:i.scenario==="live"?"live:"+i.role:i.scenario,disabled:A,onChange:F=>T(F.target.value),title:f?`${f.name}: ${Sd(t,f.role)}, ${l3[p]||p}`:"",children:[!f&&C.jsx("option",{value:"",children:"pick a scenario"}),C.jsx("optgroup",{label:"Scenarios",children:H.map(F=>C.jsx("option",{value:F.id,children:F.name},F.id))}),C.jsx("optgroup",{label:"No scenario",children:t.roles.filter(F=>!F.error).map(F=>C.jsx("option",{value:"live:"+F.id,children:Sd(t,F.id)},F.id))})]})]}),C.jsxs("div",{className:"gb-chip "+(d?"":g&&g.id==="local"?"warn":"bad"),title:p==="tools"?"The tool brain: Gemma on Edge-LLM decides and calls tools":"The chat brain picked on the classic page (LLM)",children:[C.jsx("span",{className:"lbl",children:"Brain"}),C.jsxs("b",{children:[g&&C.jsx("i",{className:"dot "+(d?"ok":g.id==="local"?"warn":"bad"),style:{marginRight:6}}),x]})]}),C.jsxs("div",{className:"gb-f",style:{flex:"0 1 150px"},children:[C.jsx("label",{className:"lbl",htmlFor:"gb-v",children:"Voice"}),C.jsxs("select",{id:"gb-v",value:s,disabled:A,onChange:F=>o(F.target.value),title:"Speech model for the persona voices",children:[C.jsx("option",{value:"1.7b",children:"Qwen3-TTS 1.7B"}),C.jsx("option",{value:"0.6b",children:"Qwen3-TTS 0.6B"})]})]}),C.jsx("span",{className:"hint gb-hint",children:y}),C.jsx("button",{className:"btn pri hit golive",disabled:!D,onClick:M,title:"Start the voice loop with this persona and scenario (G)",children:_.live?C.jsxs(C.Fragment,{children:["Live ",C.jsx("kbd",{children:"●"})]}):_.busy==="starting"?"Starting…":C.jsxs(C.Fragment,{children:["Go live ",C.jsx("kbd",{children:"G"})]})})]})]})})}const d3=["Link","Motion gate","Robot data","Robot","Battery","Voice loop","LLM","Thor GPU","Thor CPU 11–13","Console cost"],q_={};function h3(t,e){const n=q_[t]=q_[t]||[];n.push(e??null),n.length>60&&n.shift();const i=Math.max(1,...n.filter(r=>r!=null));return n.map((r,s)=>`${(s/59*100).toFixed(1)},${(26-(r??0)/i*24).toFixed(1)}`).join(" ")}function p3(){const t=nt();Or(1e3);const[e,n]=I.useState({}),i=qp(t);return t.health,I.useEffect(()=>{const r=setInterval(()=>{const s=nt.getState(),o=s.health,a={Link:s.rtt,LLM:o.llm&&o.llm.ms,"Thor GPU":o.gpu&&o.gpu.pct,"Thor CPU 11–13":o.cpu,"Console cost":o.console_cpu!=null?o.console_cpu+((o.robot||{}).cpu||0):null,Battery:((o.robot||{}).power||{}).soc};n(Object.fromEntries(Object.entries(a).map(([l,c])=>[l,h3(l,c)])))},1e3);return()=>clearInterval(r)},[]),C.jsx("div",{className:"hgrid",children:d3.map(r=>{const[,s,o]=i.find(c=>c[0]===r)||[r,"warn","no data"],a=s==="ok"?"var(--emerald)":s==="warn"?"var(--amber)":"var(--red)",l=o.split(" · ");return C.jsxs("div",{className:"hc "+(s==="ok"?"":s),children:[C.jsxs("div",{className:"t lbl",children:[C.jsx("span",{className:"dot "+s}),r]}),C.jsx("div",{className:"v",children:l[0]}),C.jsx("div",{className:"s",children:l.slice(1).join(" · ")||" "}),e[r]&&C.jsx("svg",{viewBox:"0 0 100 28",preserveAspectRatio:"none",children:C.jsx("polyline",{fill:"none",stroke:a,strokeWidth:"1.5",points:e[r]})})]},r)})})}function m3(){nt(l=>l.logVersion);const t=nt(l=>l.logPath),[e,n]=I.useState("all"),[i,r]=I.useState(!0),s=I.useRef(null);I.useLayoutEffect(()=>{i&&s.current&&(s.current.scrollTop=s.current.scrollHeight)});const o=()=>{const l=document.createElement("a");l.href=URL.createObjectURL(new Blob([Te.log.map(c=>`${c.ts} ${c.lvl} ${c.src} ${c.msg}`).join(`
`)],{type:"text/plain"})),l.download="roplay-console-"+new Date().toISOString().slice(0,19).replace(/:/g,"")+".log",l.click()};I.useEffect(()=>il(l=>l==="f"?(r(c=>!c),!0):l==="x"?(o(),!0):l==="l"?(n(c=>c==="all"?"warn":c==="warn"?"error":"all"),!0):!1),[]);const a=Te.log.filter(l=>e==="all"||l.lvl==="error"||e==="warn"&&l.lvl==="warn").slice(-1500);return C.jsx("div",{className:"screen",children:C.jsxs("div",{className:"sysmain",children:[C.jsx(p3,{}),C.jsxs("section",{className:"pane",style:{flex:"1 1 0"},children:[C.jsxs("div",{className:"ph",children:[C.jsx("h2",{children:"Logs"}),C.jsxs("div",{className:"tools",children:[C.jsx("span",{className:"hint mono",title:t,children:t.split("/").pop()}),C.jsx(iu,{value:e,onChange:n,title:"Level (L)",options:[["all","All"],["warn","Warn+"],["error","Errors"]]}),C.jsxs("button",{className:"ghost hit",onClick:o,children:["Export",C.jsx("kbd",{children:"X"})]}),C.jsxs("button",{className:"ghost hit",onClick:()=>r(!i),children:[i?"Following":"Paused",C.jsx("kbd",{children:"F"})]})]})]}),C.jsx("div",{className:"lg",ref:s,children:a.map((l,c)=>C.jsxs("div",{children:[C.jsx("span",{className:"tm",children:l.ts}),C.jsx("span",{className:"lv-"+l.lvl,children:l.lvl.toUpperCase()}),C.jsx("span",{className:"src",children:l.src}),C.jsx("span",{className:"msg",children:l.msg})]},c))})]})]})})}function g3({onClose:t}){const e=(n,i)=>C.jsxs(C.Fragment,{children:[C.jsx("kbd",{children:n}),C.jsx("span",{children:i})]});return C.jsx("div",{className:"keys",onClick:n=>{n.target===n.currentTarget&&t()},children:C.jsxs("div",{className:"card",role:"dialog","aria-label":"Keyboard shortcuts",children:[C.jsx("h2",{children:"Keyboard shortcuts"}),C.jsxs("div",{className:"g",children:[C.jsx("span",{className:"sec lbl",children:"Safety (any screen)"}),e("Space","Tap: PAUSE. Hold 1 s: START / RESUME"),e("R","Hold 1 s: RESET to the start pose"),e("E","Hold 1 s: END SESSION"),C.jsx("span",{className:"sec lbl",children:"Screens"}),e("S / O / Y","Setup / Operate / System"),e("H","Status list"),e("?","This sheet"),e("Esc","Close"),C.jsx("span",{className:"sec lbl",children:"Operate"}),e("1–3","Show / hide Cameras, 3D Sim, Conversation"),e("0","Reset the layout"),e("T","Chat / Full trace"),C.jsx("span",{className:"sec lbl",children:"Setup"}),e("G","Go live (when no session is running)"),C.jsx("span",{className:"sec lbl",children:"System"}),e("F","Follow logs"),e("L","Log level: All, Warn+, Errors"),e("X","Export logs")]})]})})}function v3(){I.useEffect(()=>{let t=nt.getState().session.live;return nt.subscribe(e=>{const n=e.session;n.live&&!t&&Zc==="Operate"&&(gh(null),is("Operate")),!n.live&&!n.busy&&t&&Zc==="Setup"&&(gh(null),is("Setup")),t=n.live})},[])}function _3(){const t=nt(r=>r.screen),e=s3(),[n,i]=I.useState(!1);return v3(),I.useEffect(()=>il((r,s)=>s.key==="?"?(i(o=>!o),!0):r==="escape"?(i(!1),!0):!1),[]),C.jsxs(C.Fragment,{children:[C.jsx(Jb,{panesMenu:C.jsx(o3,{panes:e}),onKeys:()=>i(r=>!r)}),t==="Operate"?C.jsx(a3,{panes:e}):t==="Setup"?C.jsx(f3,{}):C.jsx(m3,{}),n&&C.jsx(g3,{onClose:()=>i(!1)})]})}ly(document.getElementById("root")).render(C.jsx(_3,{}));
